from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import logging
from pathlib import Path

if TYPE_CHECKING:
    from llmar.llm.base import LLMClient
    from llmar.llm.task_base import LLMTaskClient
    from llmar.db.base import DBClient

logger = logging.getLogger(__name__)

ITEM_TABLE_NAME = "item_table"
ANNOTATION_TABLE_NAME = "annotation_table"
INTERACTION_TABLE_NAME = "interaction_table"


class LLMARConfig:
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        llm_task_client: Optional[LLMTaskClient] = None,
        db_client: Optional[DBClient] = None,
        db_path: Optional[Path] = None,
        self_reflect_num: int = 1,
        interaction_bundle_size: int = 5,
        embedding_batch_size: int = 16,
        chat_completion_batch_size: int = 8,
        exploit_annotation_search_top_k: int = 5,
        explore_annotation_search_within_user_top_k: int = 1,
        explore_annotation_search_socially_top_k: int = 1,
        mmr_lambda_for_intra_user_diversity: float = 0.5,
        item_input_num_for_self_reflection: int = 5,
    ):
        if llm_task_client is None:
            from llmar.llm.task_base_impl import LLMTaskClientImpl

            if llm_client is None:
                from llmar.llm.base_impl import LLMClientImpl

                llm_client = LLMClientImpl()
                logger.info("Initialized default LLM client.")
                llm_task_client = LLMTaskClientImpl(engine=llm_client)
                logger.info("Initialized default LLM task client.")
            elif llm_client is not None:
                llm_task_client = LLMTaskClientImpl(engine=llm_client)
                logger.info("Initialized default LLM task client.")
        self.llm_client = llm_client
        self.llm_task_client = llm_task_client

        if db_client is None:
            from llmar.db.lance_db_impl import LanceDBClientImpl

            if db_path is None:
                db_path = Path("./vector_db/default_db")
                logger.info(f"Using default DB path: {db_path.absolute()}")
            db_client = LanceDBClientImpl(
                llm_task_client,
                db_path,
                item_table_name=ITEM_TABLE_NAME,
                annotation_table_name=ANNOTATION_TABLE_NAME,
                interaction_table_name=INTERACTION_TABLE_NAME,
            )
            logger.info("Initialized default DB client.")
        self.db_client = db_client

        self.self_reflect_num = self_reflect_num
        self.interaction_bundle_size = interaction_bundle_size
        self.embedding_batch_size = embedding_batch_size
        self.chat_completion_batch_size = chat_completion_batch_size
        self.exploit_annotation_search_top_k = exploit_annotation_search_top_k
        self.explore_annotation_search_within_user_top_k = (
            explore_annotation_search_within_user_top_k
        )
        self.explore_annotation_search_socially_top_k = (
            explore_annotation_search_socially_top_k
        )
        self.mmr_lambda_for_intra_user_diversity = mmr_lambda_for_intra_user_diversity
        self.item_input_num_for_self_reflection = item_input_num_for_self_reflection
