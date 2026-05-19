from __future__ import annotations
import time
from typing import TYPE_CHECKING
import logging


from llmar.recbole.util import feature_dict_generator, FeatureType
from llmar.db.base import ItemSchema

if TYPE_CHECKING:
    from recbole.data.dataset import Dataset
    from llmar.llm.task_base import LLMTaskClient

logger = logging.getLogger(__name__)


async def test_describe_items(
    dataset: Dataset, llm_client: LLMTaskClient, start_ind: int = 0, end_ind: int = 5
):
    start = time.time()
    for i, item_dict in enumerate(feature_dict_generator(dataset, FeatureType.ITEM)):
        if item_dict[dataset.iid_field] == "[PAD]":
            continue

        if i < start_ind:
            continue
        if i >= end_ind:
            break

        item_descriptions = await llm_client.describe_items([item_dict], batch_size=1)
        item = ItemSchema(
            description=item_descriptions[0],
            item_id=int(item_dict[dataset.iid_field]),
            vector=[0.0] * llm_client.get_embedding_dimension(),
        )
        logger.debug(f"item {i + 1}")
        logger.debug(f"item dict: {item_dict}")
        logger.debug(f"item description: {item.model_dump_json(exclude={'vector'})}")

    end = time.time()
    logger.debug(f"describe_items time: {end - start} sec")
