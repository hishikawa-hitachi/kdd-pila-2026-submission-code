import asyncio
import logging
from typing import Optional
import json

import torch
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.data.interaction import Interaction
from recbole.data.dataset import Dataset
from recbole.config.configurator import Config

from llmar.core.config import LLMARConfig
from llmar.db.base import AnnotationSchema


logger = logging.getLogger(__name__)


class LLMAR(GeneralRecommender):
    def __init__(
        self,
        config: Config,
        dataset: Dataset,
        llmar_config: LLMARConfig,
    ):
        super(LLMAR, self).__init__(config, dataset)
        self.llmar_config = llmar_config

        # Register a dummy parameter since the optimizer requires at least one parameter
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        # Store dataset in member variable to access dataset metadata
        self.dataset = dataset

    def full_sort_predict(self, interaction: Interaction):
        """
        Method called during ranking evaluation.
        Receives user ID and returns scores for all items.
        """

        logger.debug("Entering full_sort_predict")
        logger.debug(f"Interaction data num: {len(interaction)}")

        from llmar.core.inter import data_dict_generator

        # Create a tensor to store recommendation scores for all items for each user given in the arguments
        scores = torch.full((len(interaction), self.n_items), -999, dtype=torch.float32)

        for user_index, user_dict in enumerate(
            data_dict_generator(self.dataset, interaction)
        ):
            user_id = user_dict[self.USER_ID]
            searched_item_public_ids = asyncio.run(
                LLMAR.recommend_item_to_user(self.llmar_config, user_id, None, top_k=10)
            )

            for rank, item_id in enumerate(searched_item_public_ids):
                internal_id = self.dataset.token2id(
                    self.dataset.iid_field, str(item_id)
                )
                scores[user_index][
                    internal_id
                ] = -rank  # Set the score for retrieved items in descending order

        return scores

    @staticmethod
    async def recommend_item_to_user(
        llmar_config: LLMARConfig,
        user_id: int,
        queries: Optional[list[str]],
        top_k: int,
    ) -> list[int]:
        # Exploitation-oriented
        logger.debug(f"Processing full_sort_predict for user_id: {user_id}")
        if queries:
            logger.debug(f"Embedding queries for user_id: {user_id}")
            embeddings = await llmar_config.llm_task_client.embed_queries(
                queries,
                batch_size=llmar_config.embedding_batch_size,
            )
            exploit_annotation = await llmar_config.db_client.search_annotations(
                embeddings,
                top_k=llmar_config.exploit_annotation_search_top_k,
                user_id=user_id,
                is_user_id_filter_on=True,
                reverse=False,
            )
        else:
            logger.debug(f"Fetching latest annotations for user_id: {user_id}")
            exploit_annotation = await llmar_config.db_client.search_recent_annotations(
                top_k=llmar_config.exploit_annotation_search_top_k,
                user_id=user_id,
                is_user_id_filter_on=True,
                reverse=False,
            )
        logger.debug(f"exploit_annotations num : {len(exploit_annotation)}")
        logger.debug(
            f"Exploit Annotations: {json.dumps([annotation.model_dump(exclude={'vector'}) for annotation in exploit_annotation], indent=2, ensure_ascii=False)}"
        )

        # Exploration-oriented
        annotation_vectors = [annotation.vector for annotation in exploit_annotation]
        task_unrelated = llmar_config.db_client.search_annotations(
            embeddings=annotation_vectors,
            top_k=llmar_config.explore_annotation_search_within_user_top_k,
            user_id=user_id,
            is_user_id_filter_on=True,
            reverse=True,
        )

        task_related = llmar_config.db_client.search_annotations(
            embeddings=annotation_vectors,
            top_k=llmar_config.explore_annotation_search_socially_top_k,
            user_id=user_id,
            is_user_id_filter_on=False,
            reverse=False,
        )

        task_other = llmar_config.db_client.search_recent_annotations(
            top_k=llmar_config.explore_annotation_search_socially_top_k,
            user_id=user_id,
            is_user_id_filter_on=False,
            reverse=False,
        )

        logger.debug("Running parallel annotation search tasks...")

        async def run_parallel_tasks():
            return await asyncio.gather(task_unrelated, task_related, task_other)

        (
            unrelated_annotations,
            related_annotations,
            other_recent_annotations,
        ) = await run_parallel_tasks()
        logger.debug(
            f"unrelated_annotations num: {len(unrelated_annotations)}, "
            f"related_annotations num: {len(related_annotations)}, "
            f"other_recent_annotations num: {len(other_recent_annotations)}"
        )
        logger.debug(
            f"Unrelated Annotations: {json.dumps([annotation.model_dump(exclude={'vector'}) for annotation in unrelated_annotations], indent=2, ensure_ascii=False)}\n"
            f"Related Annotations: {json.dumps([annotation.model_dump(exclude={'vector'}) for annotation in related_annotations], indent=2, ensure_ascii=False)}\n"
            f"Other Recent Annotations: {json.dumps([annotation.model_dump(exclude={'vector'}) for annotation in other_recent_annotations], indent=2, ensure_ascii=False)}"
        )

        # Analyze multiple search result fragments within the LLM's context window
        # Then generate search queries
        logger.debug("Generating queries from latest annotations...")
        annotation_dict = dict[str, AnnotationSchema]()
        for i, exploit_annotation in enumerate(exploit_annotation):
            annotation_dict[f"user_recent_interaction{i + 1}"] = exploit_annotation
        if unrelated_annotations:
            annotation_dict["user_other_interaction"] = unrelated_annotations[0]
        if related_annotations and len(related_annotations) > 1:
            annotation_dict["other_user_similar_interaction"] = related_annotations[1]
        if other_recent_annotations:
            annotation_dict["other_user_recent_interaction"] = other_recent_annotations[
                0
            ]

        item_queries = await llmar_config.llm_task_client.analyze_annotations_and_generate_guidance_query(
            annotation_dict,
            user_queries=queries,
            batch_size=llmar_config.chat_completion_batch_size,
        )
        logger.debug(f"Generated item queries: {item_queries}")

        # Search for items based on generated search queries
        logger.debug("Searching items from generated queries...")
        query_embeddings = await llmar_config.llm_task_client.embed_queries(
            item_queries,
            batch_size=llmar_config.embedding_batch_size,
        )
        searched_items = await llmar_config.db_client.search_items(
            query_embeddings, top_k=top_k
        )
        logger.debug(f"searched_items num: {len(searched_items)}")
        logger.debug(
            f"Searched Items: {json.dumps([item.model_dump(exclude={'vector'}) for item in searched_items], indent=2, ensure_ascii=False)}"
        )

        if llmar_config.self_reflect_num < 1:
            searched_item_public_ids = [item.item_id for item in searched_items]
            return searched_item_public_ids

        # self reflection
        self_reflect_num = int(llmar_config.self_reflect_num)
        for i in range(self_reflect_num):
            logger.debug(
                f"Refining item queries through self-reflection... (iteration {i + 1}/{self_reflect_num})"
            )
            item_queries = await llmar_config.llm_task_client.self_reflect_on_searched_items_and_improve_item_queries(
                searched_items=searched_items[
                    : llmar_config.item_input_num_for_self_reflection
                ],
                used_item_queries=item_queries,
                used_user_queries=queries,
                used_annotations=annotation_dict,
            )
            logger.debug("Searching items from generated queries...")
            query_embeddings = await llmar_config.llm_task_client.embed_queries(
                item_queries,
                batch_size=llmar_config.embedding_batch_size,
            )
            searched_items = await llmar_config.db_client.search_items(
                query_embeddings, top_k=top_k
            )
            logger.debug(f"searched_items num: {len(searched_items)}")
            logger.debug(
                f"Searched Items: {json.dumps([item.model_dump(exclude={'vector'}) for item in searched_items], indent=2, ensure_ascii=False)}"
            )

        searched_item_public_ids = [item.item_id for item in searched_items]
        return searched_item_public_ids
