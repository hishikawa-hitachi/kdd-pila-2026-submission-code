from typing import Coroutine, Any, Dict, Optional, TypeVar, Union
import logging
import asyncio
from pathlib import Path

import pyarrow as pa
import numpy as np
from lancedb.query import AsyncVectorQuery
import numpy.typing as npt

from .base import AnnotationSchema, ItemSchema, InteractionSchema
from .lance_db_middleware import LanceDBClientMiddleware
from llmar.llm.task_base import LLMTaskClient

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _batch_items(items: list[T], batch_size: int = 1000) -> list[list[T]]:
    """
    Split a list into batches of specified size.

    Args:
        items: List to batch
        batch_size: Maximum size of each batch (default: 1000)

    Returns:
        List of batches
    """
    if not items:
        return []
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


class LanceDBClientImpl(LanceDBClientMiddleware):
    def __init__(
        self,
        llm_client: LLMTaskClient,
        vector_db_dir_path: Path,
        item_table_name: str,
        annotation_table_name: str,
        interaction_table_name: str,
    ):
        super().__init__(
            vector_db_dir_path=vector_db_dir_path,
            text_embedding_dim=llm_client.get_embedding_dimension(),
            item_table_name=item_table_name,
            annotation_table_name=annotation_table_name,
            interaction_table_name=interaction_table_name,
        )
        self.llm_client = llm_client

    # Preparation
    async def save_items(self, items: list[ItemSchema]) -> None:
        table = await self._get_item_table()
        lance_items = [self.get_items_from_domain(item) for item in items]
        await table.add([item.model_dump() for item in lance_items])

    async def save_interactions(self, interactions: list[InteractionSchema]) -> None:
        table = await self._get_interaction_table()
        lance_interactions = [
            self.get_interactions_from_domain(interaction)
            for interaction in interactions
        ]
        await table.add(
            [interaction.model_dump() for interaction in lance_interactions]
        )

    async def save_annotations(self, annotations: list[AnnotationSchema]) -> None:
        table = await self._get_annotation_table()
        lance_annotations = [
            self.get_annotations_from_domain(annotation) for annotation in annotations
        ]
        await table.add([annotation.model_dump() for annotation in lance_annotations])

    async def get_unregistered_items_by_id(
        self, items: list[ItemSchema]
    ) -> list[ItemSchema]:
        if not items:
            return []

        # Extract item IDs
        item_ids = [item.item_id for item in items]

        # Batch the IDs
        batches = _batch_items(item_ids, batch_size=1000)

        # Query database for existing IDs
        existing_ids: set[int] = set()
        item_table = await self._get_item_table()

        for batch in batches:
            try:
                where_clause = f"item_id IN ({', '.join(map(str, batch))})"
                query = item_table.query().where(where_clause)
                result = await query.to_list()

                # Extract IDs from results
                existing_ids.update(item["item_id"] for item in result)

            except Exception as e:
                logger.error(f"Error querying items in batch: {e}")
                raise  # Re-raise to propagate error

        # Filter out existing items
        return [item for item in items if item.item_id not in existing_ids]

    async def get_unregistered_interactions_by_id(
        self, interactions: list[InteractionSchema]
    ) -> list[InteractionSchema]:
        if not interactions:
            return []

        # Extract interaction IDs
        interaction_ids = [interaction.interaction_id for interaction in interactions]
        # Batch the IDs
        batches = _batch_items(interaction_ids, batch_size=1000)

        # Query database for existing IDs
        existing_ids: set[int] = set()
        interaction_table = await self._get_interaction_table()
        for batch in batches:
            try:
                where_clause = f"interaction_id IN ({', '.join(map(str, batch))})"
                query = interaction_table.query().where(where_clause)
                result = await query.to_list()

                # Extract IDs from results
                existing_ids.update(
                    interaction["interaction_id"] for interaction in result
                )
            except Exception as e:
                logger.error(f"Error querying interaction in batch: {e}")
                raise  # Re-raise to propagate error

        # Filter out existing interactions
        return [
            interaction
            for interaction in interactions
            if interaction.interaction_id not in existing_ids
        ]

    async def get_unregistered_annotations_by_id(
        self, annotations: list[AnnotationSchema]
    ) -> list[AnnotationSchema]:
        if not annotations:
            return []

        # Extract annotation IDs
        annotation_ids = [annotation.id for annotation in annotations]

        # Batch the IDs
        batches = _batch_items(annotation_ids, batch_size=1000)

        # Query database for existing IDs
        existing_ids: set[str] = set()
        annotation_table = await self._get_annotation_table()

        for batch in batches:
            try:
                # TODO: SQL injection, single quote handling
                formatted_ids = [
                    f"'{x}'" if isinstance(x, str) else str(x) for x in batch
                ]
                where_clause = f"id IN ({', '.join(formatted_ids)})"
                query = annotation_table.query().where(where_clause)
                result = await query.to_list()

                # Extract IDs from results
                existing_ids.update(annotation["id"] for annotation in result)

            except Exception as e:
                logger.error(f"Error querying annotations in batch: {e}")
                raise  # Re-raise to propagate error

        # Filter out existing annotations
        return [
            annotation
            for annotation in annotations
            if annotation.id not in existing_ids
        ]

    async def search_items_by_ids(self, item_ids: list[int]) -> list[ItemSchema]:
        if not item_ids:
            return []
        item_table = await self._get_item_table()
        try:
            query = item_table.query().where(
                f"item_id IN ({', '.join(map(str, item_ids))})"
            )
            result = await query.to_list()
            return [ItemSchema(**item) for item in result]
        except Exception as e:
            logger.error(f"Error during search_items_by_ids: {e}")
            return []

    async def search_recent_interactions(
        self, user_id: int, top_k: Optional[int] = None, reverse: bool = False
    ) -> list[InteractionSchema]:
        table = await self._get_interaction_table()

        try:
            # Build the query
            query = table.query()

            # Apply user_id filtering if needed
            query = query.where(f"user_id = {user_id}")

            # Execute query and get results
            result = await query.to_arrow()

        except Exception as e:
            logger.error(f"Error during search_recent_interactions: {e}")
            return []

        # Convert to InteractionSchema list
        interactions = []
        result_dict = result.to_pydict()
        num_rows = len(result_dict["item_id"])

        for i in range(num_rows):
            try:
                interaction = InteractionSchema(
                    interaction_id=result_dict["interaction_id"][i],
                    user_id=result_dict["user_id"][i],
                    item_id=result_dict["item_id"][i],
                    timestamp=result_dict["timestamp"][i],
                    negative_item_ids=result_dict["negative_item_ids"][i],
                )
                interactions.append(interaction)
            except Exception as e:
                logger.error(
                    f"Error creating InteractionSchema for user_id {result_dict['user_id'][i]}: {e}"
                )
                continue

        # Sort by timestamp in memory using Python
        interactions.sort(key=lambda x: x.timestamp, reverse=not reverse)

        return interactions[:top_k]

    async def search_recent_annotations(
        self,
        top_k: int,
        user_id: int,
        is_user_id_filter_on: bool = True,
        reverse: bool = False,
    ) -> list[AnnotationSchema]:
        table = await self._get_annotation_table()

        try:
            # Build the query
            query = table.query()

            # Apply user_id filtering if needed
            if is_user_id_filter_on:
                query = query.where(f"user_id = {user_id}")

            # Execute query and get results
            result = await query.to_arrow()

        except Exception as e:
            logger.error(f"Error during search_latest_annotations: {e}")
            return []

        # Convert to AnnotationSchema list
        annotations = []
        result_dict = result.to_pydict()
        num_rows = len(result_dict["id"])

        for i in range(num_rows):
            try:
                annotation = AnnotationSchema(
                    id=result_dict["id"][i],
                    vector=result_dict["vector"][i],
                    description=result_dict["description"][i],
                    timestamp=result_dict["timestamp"][i],
                    # ratings=result_dict["ratings"][i],
                    item_ids=result_dict["item_ids"][i],
                    user_id=result_dict["user_id"][i],
                )
                annotations.append(annotation)
            except Exception as e:
                logger.error(
                    f"Error creating AnnotationSchema for id {result_dict['id'][i]}: {e}"
                )
                continue

        # Sort by timestamp in memory using Python
        annotations.sort(key=lambda x: x.timestamp, reverse=not reverse)

        if top_k is None:
            return annotations
        else:
            return annotations[:top_k]

    async def search_items(
        self,
        embeddings: Union[list[list[float]], npt.NDArray],
        top_k: int,
        reverse: bool = False,
    ) -> list[ItemSchema]:
        if len(embeddings) == 0:
            return []

        table = await self._get_item_table()

        # Prepare query vectors
        query_vectors = np.array(embeddings).astype("float32")

        if reverse:
            query_vectors = -query_vectors

        # Perform vector search
        try:
            query_tasks: list[Coroutine[Any, Any, AsyncVectorQuery]] = []
            for vector in query_vectors:
                query_tasks.append(table.search(vector, query_type="vector"))
            query_results = await asyncio.gather(*query_tasks)
        except Exception as e:
            logger.error(f"Error during vector search: {e}")
            return []

        # Filter search results
        try:
            search_tasks: list[Coroutine[Any, Any, pa.Table]] = []
            for query in query_results:
                search_tasks.append(query.limit(top_k * 10).to_arrow())
            search_results: list[pa.Table] = await asyncio.gather(*search_tasks)
        except Exception as e:
            logger.error(f"Error during filtering search results: {e}")
            return []

        # Sort by RRF score in descending order
        sorted_results = self._apply_rrf_to_item(search_results)

        # Select top-k results
        top_results = sorted_results[:top_k]

        # Convert to list of ItemSchema
        items = []
        for item_id, result in top_results:
            try:
                item = ItemSchema(**result["data"])
                items.append(item)
            except Exception as e:
                logger.error(f"Error creating ItemSchema for id {item_id}: {e}")
                continue

        return items

    # Inference
    async def search_annotations(
        self,
        embeddings: Union[list[list[float]], npt.NDArray],
        top_k: int,
        user_id: int,
        is_user_id_filter_on: bool = True,
        reverse: bool = False,
    ) -> list[AnnotationSchema]:
        if len(embeddings) == 0:
            return []

        table = await self._get_annotation_table()

        # Prepare query vectors
        user_query_vectors = np.array(embeddings).astype("float32")
        if reverse:
            user_query_vectors = -user_query_vectors

        # Perform vector search
        try:
            query_tasks: list[Coroutine[Any, Any, AsyncVectorQuery]] = []
            for vector in user_query_vectors:
                query_tasks.append(table.search(vector, query_type="vector"))
            query_results = await asyncio.gather(*query_tasks)
        except Exception as e:
            logger.error(f"Error during vector search: {e}")
            return []

        # Filter search results
        # Apply user_id filtering if needed
        try:
            search_tasks: list[Coroutine[Any, Any, pa.Table]] = []
            for query in query_results:
                if is_user_id_filter_on:
                    query = query.where(f"user_id = {user_id}")
                search_tasks.append(query.limit(top_k * 10).to_arrow())
            search_results: list[pa.Table] = await asyncio.gather(*search_tasks)
        except Exception as e:
            logger.error(f"Error during filtering search results: {e}")
            return []

        # Sort by RRF score in descending order
        sorted_results = self._apply_rrf_to_annotation(search_results)

        # Select top-k results
        top_results = sorted_results[:top_k]

        # Convert to list of AnnotationSchema
        annotations = []
        for annotation_id, result in top_results:
            try:
                annotation = AnnotationSchema(**result["data"])
                annotations.append(annotation)
            except Exception as e:
                logger.error(
                    f"Error creating AnnotationSchema for id {annotation_id}: {e}"
                )
                continue

        return annotations

    def _apply_rrf_to_annotation(self, search_results: list[pa.Table]):
        k = 60  # RRF parameter
        rrf_scores: Dict[int, Dict[str, Any]] = {}

        # 1. Calculate RRF score for each table
        for table in search_results:
            # Convert PyArrow Table to Python dictionary
            table_dict = table.to_pydict()
            num_rows = len(table_dict["id"])

            # Calculate RRF score for each row
            for rank in range(num_rows):
                annotation_id = table_dict["id"][rank]
                rrf_score = 1.0 / (k + rank)

                if annotation_id in rrf_scores:
                    # For existing IDs, sum the scores
                    rrf_scores[annotation_id]["score"] += rrf_score
                else:
                    # For new IDs, save the data and score
                    rrf_scores[annotation_id] = {
                        "score": rrf_score,
                        "data": {
                            "id": annotation_id,
                            "vector": table_dict["vector"][rank],
                            "description": table_dict["description"][rank],
                            "timestamp": table_dict["timestamp"][rank],
                            # "ratings": table_dict["ratings"][rank],
                            "item_ids": table_dict["item_ids"][rank],
                            "user_id": table_dict["user_id"][rank],
                        },
                    }

        # 2. Sort by RRF score in descending order
        sorted_results = sorted(
            rrf_scores.items(), key=lambda x: x[1]["score"], reverse=True
        )

        return sorted_results

    def _apply_rrf_to_item(self, search_results: list[pa.Table]):
        k = 60  # RRF parameter
        rrf_scores: Dict[int, Dict[str, Any]] = {}

        # 1. Calculate RRF score for each table
        for table in search_results:
            # Convert PyArrow Table to Python dictionary
            table_dict = table.to_pydict()
            num_rows = len(table_dict["item_id"])

            # Calculate RRF score for each row
            for rank in range(num_rows):
                item_id = table_dict["item_id"][rank]
                rrf_score = 1.0 / (k + rank)

                if item_id in rrf_scores:
                    # For existing IDs, sum the scores
                    rrf_scores[item_id]["score"] += rrf_score
                else:
                    # For new IDs, save the data and score
                    rrf_scores[item_id] = {
                        "score": rrf_score,
                        "data": {
                            "item_id": item_id,
                            "vector": table_dict["vector"][rank],
                            "description": table_dict["description"][rank],
                        },
                    }

        # 2. Sort by RRF score in descending order
        sorted_results = sorted(
            rrf_scores.items(), key=lambda x: x[1]["score"], reverse=True
        )

        return sorted_results


if __name__ == "__main__":
    # type checking
    from .base import DBClient
    from llmar.llm.task_base import LLMTaskClient

    llm_client: LLMTaskClient
    _: DBClient = LanceDBClientImpl(llm_client, Path("dummy"), "", "", "")  # pyright: ignore[reportUnboundVariable]  # noqa: F821
