import logging
from typing import Protocol, Optional, Union

import numpy.typing as npt
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ItemSchema(BaseModel):
    item_id: int
    vector: list[float]
    description: str


class InteractionSchema(BaseModel):
    interaction_id: int
    user_id: int
    item_id: int
    timestamp: float
    negative_item_ids: list[int]
    rating: Optional[float] = None


class AnnotationSchema(BaseModel):
    id: str
    vector: list[float]
    description: str
    timestamp: float
    item_ids: list[int]
    user_id: int

    @property
    def interaction_ids(self) -> list[int]:
        return [int(interaction_id) for interaction_id in self.id.split("_")]

    @staticmethod
    def create_annotation_id(interaction_ids: list[int]) -> str:
        return "_".join(
            str(interaction_id) for interaction_id in sorted(interaction_ids)
        )


class DBClient(Protocol):
    async def save_items(self, items: list[ItemSchema]) -> None: ...

    async def save_interactions(
        self, interactions: list[InteractionSchema]
    ) -> None: ...

    async def save_annotations(self, annotations: list[AnnotationSchema]) -> None: ...

    async def get_unregistered_items_by_id(
        self, items: list[ItemSchema]
    ) -> list[ItemSchema]: ...

    async def get_unregistered_interactions_by_id(
        self, interactions: list[InteractionSchema]
    ) -> list[InteractionSchema]: ...

    async def get_unregistered_annotations_by_id(
        self, annotations: list[AnnotationSchema]
    ) -> list[AnnotationSchema]: ...

    async def search_items_by_ids(self, item_ids: list[int]) -> list[ItemSchema]: ...

    async def search_recent_interactions(
        self,
        user_id: int,
        top_k: Optional[int] = None,
        reverse: bool = False,
    ) -> list[InteractionSchema]: ...

    async def search_recent_annotations(
        self,
        top_k: int,
        user_id: int,
        is_user_id_filter_on: bool = True,
        reverse: bool = False,
    ) -> list[AnnotationSchema]: ...

    async def search_items(
        self,
        embeddings: Union[list[list[float]], npt.NDArray],
        top_k: int,
        reverse: bool = False,
    ) -> list[ItemSchema]: ...

    async def search_annotations(
        self,
        embeddings: Union[list[list[float]], npt.NDArray],
        top_k: int,
        user_id: int,
        is_user_id_filter_on: bool = True,
        reverse: bool = False,
    ) -> list[AnnotationSchema]: ...
