from __future__ import annotations
import asyncio
from typing import TYPE_CHECKING
import logging

from tqdm.contrib.logging import logging_redirect_tqdm
from tqdm import tqdm
from llmar.recbole.util import (
    FeatureType,
    separate_feature_dict,
    separate_negative_sampling_dict,
    feature_dict_generator,
)
from llmar.db.base import InteractionSchema, AnnotationSchema
from llmar.recbole.util import (
    data_dict_generator,
)

if TYPE_CHECKING:
    from recbole.data.dataset import Dataset
    from llmar.db.base import DBClient
    from llmar.llm.task_base import LLMTaskClient
    from recbole.data.dataloader.general_dataloader import TrainDataLoader

logger = logging.getLogger(__name__)


async def register_interactions(
    train_data: TrainDataLoader,
    dataset: Dataset,
    db_client: DBClient,
):
    iterator = tqdm(
        train_data,
        desc="Registering interactions",
        unit="interaction batch",
    )

    interaction_id = 0

    with logging_redirect_tqdm():
        for batch_idx, interaction in enumerate(iterator):
            logger.debug("Processing interaction batch...")
            logger.debug(f"Batch index: {batch_idx}")
            logger.debug(f"Batch length: {len(interaction)}")

            interactions: list[InteractionSchema] = []
            for d in data_dict_generator(dataset, interaction):
                pos, neg = separate_negative_sampling_dict(dataset, d)
                pos_feature_dict = separate_feature_dict(dataset, pos)
                neg_feature_dict = separate_feature_dict(dataset, neg)
                # pos_user_dict = pos_feature_dict[FeatureType.USER]
                # pos_item_dict = pos_feature_dict[FeatureType.ITEM]
                pos_interaction_dict = pos_feature_dict[FeatureType.INTERACTION]
                # neg_user_dict = neg_feature_dict[FeatureType.USER]
                neg_item_dict = neg_feature_dict[FeatureType.ITEM]
                # neg_interaction_dict = neg_feature_dict[FeatureType.INTERACTION]

                negative_item_ids = [neg_item_dict[dataset.iid_field]]
                # print("Pos interaction dict:", pos_interaction_dict)
                # print("neg interaction dict:", neg_interaction_dict)
                interactions.append(
                    InteractionSchema(
                        **pos_interaction_dict,
                        negative_item_ids=negative_item_ids,
                        interaction_id=interaction_id,
                    )
                )
                interaction_id += 1

            all_ids = {inter.interaction_id for inter in interactions}
            interactions = await db_client.get_unregistered_interactions_by_id(
                interactions
            )
            unregistered_ids = {inter.interaction_id for inter in interactions}
            logger.debug(f"skipping {all_ids - unregistered_ids} interactions.")

            if interactions:
                await db_client.save_interactions(interactions)


async def annotate_user_interactions(
    dataset: Dataset,
    db_client: DBClient,
    llm_task_client: LLMTaskClient,
    interaction_bundle_size: int,
    embedding_batch_size: int,
    chat_completion_batch_size: int,
):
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
        # print(f"Annotating interactions for user {user_id}...")
        interaction_bundles = await _get_unregistered_interaction_bundle_by_id(
            db_client=db_client,
            interaction_bundles=interaction_bundles,
        )

        if interaction_bundles:
            # print(f"Describing {len(interaction_bundles)} interaction bundles...")
            bundles_descriptions = await _describe_interactions(
                user_info=user_info,
                item_dict=item_dict,
                interaction_bundles=interaction_bundles,
                llm_task_client=llm_task_client,
                chat_completion_batch_size=chat_completion_batch_size,
            )

            bundles_embeddings = await llm_task_client.embed_batched_interaction(
                interactions_descriptions=bundles_descriptions,
                batch_size=embedding_batch_size,
            )

            annotations: list[AnnotationSchema] = []
            for (
                bundle_description,
                bundle_embedding,
                interaction_bundle,
            ) in zip(bundles_descriptions, bundles_embeddings, interaction_bundles):
                latest_timestamp = max(
                    interaction.timestamp for interaction in interaction_bundle
                )
                item_ids = [interaction.item_id for interaction in interaction_bundle]
                annotations.append(
                    AnnotationSchema(
                        id=AnnotationSchema.create_annotation_id(
                            [
                                interaction.interaction_id
                                for interaction in interaction_bundle
                            ]
                        ),
                        vector=bundle_embedding.tolist(),
                        description=bundle_description,
                        timestamp=latest_timestamp,
                        item_ids=item_ids,
                        user_id=user_id,
                    )
                )
            await db_client.save_annotations(annotations)


async def _generate_user_interaction_bundles(
    dataset: Dataset,
    db_client: DBClient,
    interaction_bundle_size: int,
):
    iterator = tqdm(
        feature_dict_generator(dataset, FeatureType.USER),
        desc="Annotating interactions",
        unit="user",
        total=dataset.user_num,
    )

    with logging_redirect_tqdm():
        for user_info in iterator:
            logger.debug(f"User info: {user_info}")

            user_id = user_info[dataset.uid_field]
            # Fetch user interactions from DB
            user_interactions = await db_client.search_recent_interactions(
                user_id=user_id, reverse=False
            )
            logger.debug(f"User {user_id} has {len(user_interactions)} interactions.")
            if len(user_interactions) == 0:
                continue

            # Fetch item descriptions from DB
            item_ids = [interaction.item_id for interaction in user_interactions]
            logger.debug(
                f"Fetching {len(item_ids)} items for user {user_id} from DB..."
            )
            items = await db_client.search_items_by_ids(item_ids=item_ids)
            logger.debug(f"Fetched {len(items)} items from DB.")
            item_dict = {item.item_id: item.description for item in items}

            interaction_bundles = [
                user_interactions[i : i + interaction_bundle_size]
                for i in range(0, len(user_interactions), interaction_bundle_size)
            ]

            yield user_id, user_info, item_dict, interaction_bundles


async def _describe_interactions(
    user_info: dict,
    item_dict: dict,
    interaction_bundles: list[list[InteractionSchema]],
    llm_task_client: LLMTaskClient,
    chat_completion_batch_size: int,
) -> list[str]:
    tasks = []
    for interaction_bundle in interaction_bundles:
        tasks.append(
            llm_task_client.annotate_batched_interaction(
                specific_user_interactions=interaction_bundle,
                user_information_dict=user_info,
                item_id_key_and_item_description_value_dict=item_dict,
                batch_size=chat_completion_batch_size,
            )
        )
    return await asyncio.gather(*tasks)


async def _get_unregistered_interaction_bundle_by_id(
    db_client: DBClient,
    interaction_bundles: list[list[InteractionSchema]],
) -> list[list[InteractionSchema]]:
    interactions_bundle_id_map = dict()
    dummy_annotations = []
    all_annotation_ids = set()
    for interaction_bundle in interaction_bundles:
        interaction_ids = [
            interaction.interaction_id for interaction in interaction_bundle
        ]
        annotation_id = AnnotationSchema.create_annotation_id(interaction_ids)
        all_annotation_ids.add(annotation_id)
        interactions_bundle_id_map[annotation_id] = interaction_bundle
        dummy_annotations.append(
            AnnotationSchema(
                id=annotation_id,
                vector=[],
                description="",
                timestamp=0,
                item_ids=[],
                user_id=0,
            )
        )
    unregistered_annotations = await db_client.get_unregistered_annotations_by_id(
        dummy_annotations
    )
    unregistered_ids = {annotation.id for annotation in unregistered_annotations}
    logger.debug(
        f"skipping {all_annotation_ids - unregistered_ids} interaction bundles (annotation)."
    )
    return [
        interactions_bundle_id_map[annotation.id]
        for annotation in unregistered_annotations
    ]
