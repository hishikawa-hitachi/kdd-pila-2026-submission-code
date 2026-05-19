from __future__ import annotations
from typing import TYPE_CHECKING, Protocol, Optional

import numpy.typing as npt
from pydantic import BaseModel


if TYPE_CHECKING:
    from llmar.db.base import AnnotationSchema, InteractionSchema, ItemSchema


class RefinedQueryResponse(BaseModel):
    reflection: str
    new_queries: list[str]


class LLMTaskClient(Protocol):
    def get_embedding_dimension(self) -> int: ...

    # Preparation
    async def embed_items(
        self,
        item_descriptions: list[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray: ...

    async def describe_items(
        self,
        item_dicts: list[dict],
        batch_size: int,
        **kwargs,
    ) -> list[str]: ...

    # training
    async def annotate_batched_interaction(
        self,
        specific_user_interactions: list[InteractionSchema],
        user_information_dict: dict,
        item_id_key_and_item_description_value_dict: dict,
        batch_size: int,
        **kwargs,
    ) -> str: ...

    async def embed_batched_interaction(
        self,
        interactions_descriptions: list[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray: ...

    # inference
    async def embed_queries(
        self, queries: list[str], batch_size: int, **kwargs
    ) -> npt.NDArray: ...

    async def analyze_annotations_and_generate_guidance_query(
        self,
        annotations: dict[str, AnnotationSchema],
        user_queries: Optional[list[str]],
        batch_size: int,
        **kwargs,
    ) -> list[str]: ...

    async def self_reflect_on_searched_items_and_improve_item_queries(
        self,
        searched_items: list[ItemSchema],
        used_item_queries: list[str],
        used_user_queries: Optional[list[str]],
        used_annotations: dict[str, AnnotationSchema],
        **kwargs,
    ) -> list[str]: ...
