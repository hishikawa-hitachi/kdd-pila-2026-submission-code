from __future__ import annotations
from typing import TYPE_CHECKING
import logging

from llmar.db.base import AnnotationSchema
from llmar.core.inter import (
    _generate_user_interaction_bundles,
)

if TYPE_CHECKING:
    from recbole.data.dataset import Dataset
    from llmar.db.base import DBClient
    from llmar.llm.task_base import LLMTaskClient

logger = logging.getLogger(__name__)


async def annotate_user_interactions(
    dataset: Dataset,
    db_client: DBClient,
    llm_task_client: LLMTaskClient,
    interaction_bundle_size: int,
    start_ind: int = 0,
    end_ind: int = 5,
):
    index = 0
    async for (
        user_id,
        user_info,
        item_dict,
        interaction_bundles,
    ) in _generate_user_interaction_bundles(
        dataset=dataset,
        db_client=db_client,
        interaction_bundle_size=interaction_bundle_size,
    ):
        logger.debug(f"Annotating interactions for user {user_id}...")
        logger.debug(f"User info: {user_info}")
        for interaction_bundle in interaction_bundles:
            if index < start_ind:
                index += 1
                continue
            if index >= end_ind:
                break
            index += 1

            for inter in interaction_bundle:
                logger.debug(f"Interaction data: {inter.model_dump_json()}")

            annotation = await llm_task_client.annotate_batched_interaction(
                specific_user_interactions=interaction_bundle,
                user_information_dict=user_info,
                item_id_key_and_item_description_value_dict=item_dict,
                batch_size=1,
            )

            latest_timestamp = max(
                interaction.timestamp for interaction in interaction_bundle
            )
            item_ids = [interaction.item_id for interaction in interaction_bundle]
            interaction_ids = [
                interaction.interaction_id for interaction in interaction_bundle
            ]
            annotation_data = AnnotationSchema(
                id=AnnotationSchema.create_annotation_id(interaction_ids),
                vector=[0.0] * llm_task_client.get_embedding_dimension(),
                description=annotation,
                timestamp=latest_timestamp,
                item_ids=item_ids,
                user_id=user_id,
            )

            logger.debug(f"Generated annotation: {annotation_data.model_dump_json()}")
