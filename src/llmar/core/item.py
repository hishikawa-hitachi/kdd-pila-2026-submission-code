from __future__ import annotations
from typing import TYPE_CHECKING
from itertools import islice
import logging

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from llmar.recbole.util import feature_dict_generator, FeatureType
from llmar.db.base import ItemSchema

if TYPE_CHECKING:
    from recbole.data.dataset import Dataset
    from llmar.db.base import DBClient
    from llmar.llm.task_base import LLMTaskClient

logger = logging.getLogger(__name__)


async def register_items_in_db(
    dataset: Dataset,
    llm_client: LLMTaskClient,
    db_client: DBClient,
    embedding_batch_size: int,
    chat_completion_batch_size: int,
):
    total_items = dataset.item_num
    it = feature_dict_generator(dataset, FeatureType.ITEM)
    with logging_redirect_tqdm():
        with tqdm(total=total_items, desc="Registering items", unit="item") as pbar:
            while batched_items := list(islice(it, chat_completion_batch_size)):
                # Record batch size before filtering for progress bar updates
                current_batch_len = len(batched_items)

                # Exclude the 0th item as it's a RecBole dummy containing only [PAD]
                batched_items = [
                    item for item in batched_items if item[dataset.iid_field] != "[PAD]"
                ]

                batched_items = await _get_unregistered_item_dicts_by_id(
                    db_client, batched_items, dataset
                )

                if batched_items:
                    item_descriptions = await llm_client.describe_items(
                        batched_items, batch_size=chat_completion_batch_size
                    )
                    item_embeddings = await llm_client.embed_items(
                        item_descriptions, batch_size=embedding_batch_size
                    )

                    items = [
                        ItemSchema(
                            description=item_descriptions[i],
                            item_id=int(batched_items[i][dataset.iid_field]),
                            vector=item_embeddings[i],
                        )
                        for i in range(len(batched_items))
                    ]

                    await db_client.save_items(items)

                # Update progress bar after processing (using pre-filter count keeps it aligned with overall progress)
                pbar.update(current_batch_len)


async def _get_unregistered_item_dicts_by_id(
    db_client: DBClient,
    item_dicts: list[dict],
    dataset: Dataset,
) -> list[dict]:
    # Get the set of item_ids from input arguments
    item_ids = {int(item_dict[dataset.iid_field]) for item_dict in item_dicts}

    # Exclude IDs already registered in the database
    dummy_items = [ItemSchema(description="", item_id=i, vector=[]) for i in item_ids]
    unregistered_items = await db_client.get_unregistered_items_by_id(dummy_items)
    unregistered_item_ids = {item.item_id for item in unregistered_items}

    logger.debug(f"skipping {item_ids - unregistered_item_ids} items.")

    # Return only item_dicts that were not excluded
    unregistered_item_dicts = list()
    for item_dict in item_dicts:
        item_id = item_dict[dataset.iid_field]
        item_id = int(item_id)
        if item_id in unregistered_item_ids:
            unregistered_item_dicts.append(item_dict)

    return unregistered_item_dicts
