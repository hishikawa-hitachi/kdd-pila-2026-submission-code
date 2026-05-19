from typing import Optional
from pathlib import Path
import logging

import lancedb
from lancedb.pydantic import LanceModel, Vector

from .base import AnnotationSchema, ItemSchema, InteractionSchema

logger = logging.getLogger(__name__)


class LanceDBClientMiddleware:
    def __init__(
        self,
        vector_db_dir_path: Path,
        text_embedding_dim: int,
        item_table_name: str,
        annotation_table_name: str,
        interaction_table_name: str,
    ) -> None:
        self._db_instance: Optional[lancedb.AsyncConnection] = None
        self.vector_db_dir_path = vector_db_dir_path
        self.item_table_name = item_table_name
        self.annotation_table_name = annotation_table_name
        self.interaction_table_name = interaction_table_name
        self.item_lance_db_schema = self._create_item_schema(text_embedding_dim)
        self.annotation_lance_db_schema = self._create_annotation_schema(
            text_embedding_dim
        )
        self.interaction_lance_db_schema = self._create_interaction_schema()

    def _create_item_schema(self, text_embedding_dim: int):
        class ItemSchemaLanceDB(LanceModel, ItemSchema):
            vector: Vector(text_embedding_dim)  # pyright: ignore[reportInvalidTypeForm]

        return ItemSchemaLanceDB

    def _create_annotation_schema(self, text_embedding_dim: int):
        class AnnotationSchemaLanceDB(AnnotationSchema, LanceModel):
            vector: Vector(text_embedding_dim)  # pyright: ignore[reportInvalidTypeForm]

        return AnnotationSchemaLanceDB

    def _create_interaction_schema(self):
        class InteractionSchemaLanceDB(LanceModel, InteractionSchema): ...

        return InteractionSchemaLanceDB

    def get_items_from_domain(
        self,
        item: ItemSchema,
    ):
        return self.item_lance_db_schema(
            item_id=item.item_id,
            vector=item.vector,
            description=item.description,
        )

    def get_annotations_from_domain(
        self,
        annotation: AnnotationSchema,
    ):
        return self.annotation_lance_db_schema(
            id=annotation.id,
            vector=annotation.vector,
            description=annotation.description,
            timestamp=annotation.timestamp,
            item_ids=annotation.item_ids,
            user_id=annotation.user_id,
        )

    def get_interactions_from_domain(
        self,
        interaction: InteractionSchema,
    ):
        return self.interaction_lance_db_schema(
            interaction_id=interaction.interaction_id,
            user_id=interaction.user_id,
            item_id=interaction.item_id,
            timestamp=interaction.timestamp,
            negative_item_ids=interaction.negative_item_ids,
        )

    async def _get_db_instance(self) -> lancedb.AsyncConnection:
        if self._db_instance is None:
            logger.info(f"Connecting to LanceDB at {self.vector_db_dir_path}")
            self._db_instance = await lancedb.connect_async(self.vector_db_dir_path)
        return self._db_instance

    async def _check_table_exists(self, table_name: str) -> bool:
        db = await self._get_db_instance()
        table_names = await db.table_names()
        return table_name in table_names

    async def _get_item_table(self) -> lancedb.AsyncTable:
        db = await self._get_db_instance()
        if await self._check_table_exists(self.item_table_name):
            logger.debug(f"Opening existing table: {self.item_table_name}")
            return await db.open_table(self.item_table_name)
        else:
            logger.info(f"Creating new table: {self.item_table_name}")
            return await db.create_table(
                self.item_table_name, schema=self.item_lance_db_schema, mode="overwrite"
            )

    async def _get_annotation_table(self) -> lancedb.AsyncTable:
        db = await self._get_db_instance()
        if await self._check_table_exists(self.annotation_table_name):
            logger.debug(f"Opening existing table: {self.annotation_table_name}")
            return await db.open_table(self.annotation_table_name)
        else:
            logger.info(f"Creating new table: {self.annotation_table_name}")
            return await db.create_table(
                self.annotation_table_name,
                schema=self.annotation_lance_db_schema,
                mode="overwrite",
            )

    async def _get_interaction_table(self) -> lancedb.AsyncTable:
        db = await self._get_db_instance()
        if await self._check_table_exists(self.interaction_table_name):
            logger.debug(f"Opening existing table: {self.interaction_table_name}")
            return await db.open_table(self.interaction_table_name)
        else:
            logger.info(f"Creating new table: {self.interaction_table_name}")
            return await db.create_table(
                self.interaction_table_name,
                schema=self.interaction_lance_db_schema,
                mode="overwrite",
            )

    async def clear_tables(self) -> None:
        db = await self._get_db_instance()
        if await self._check_table_exists(self.item_table_name):
            logger.info(f"Dropping table: {self.item_table_name}")
            await db.drop_table(self.item_table_name)
        if await self._check_table_exists(self.annotation_table_name):
            logger.info(f"Dropping table: {self.annotation_table_name}")
            await db.drop_table(self.annotation_table_name)
        if await self._check_table_exists(self.interaction_table_name):
            logger.info(f"Dropping table: {self.interaction_table_name}")
            await db.drop_table(self.interaction_table_name)

    # async def get_vector_table_overview(self) -> None:
    #     item_table = await self._get_item_table()
    #     stats = await item_table.stats()
    #     schema = await item_table.schema()
    #     stats = json.dumps(stats, indent=2)
    #     print("item_table overview:")
    #     print("stats")
    #     print(stats)
    #     print("schema")
    #     print(schema)

    #     print()

    #     annotation_table = await self._get_annotation_table()
    #     stats = await annotation_table.stats()
    #     schema = await annotation_table.schema()
    #     stats = json.dumps(stats, indent=2)
    #     print("annotation_table overview:")
    #     print("stats")
    #     print(stats)
    #     print("schema")
    #     print(schema)

    #     print()

    #     interaction_table = await self._get_interaction_table()
    #     stats = await interaction_table.stats()
    #     schema = await interaction_table.schema()
    #     stats = json.dumps(stats, indent=2)
    #     print("interaction_table overview:")
    #     print("stats")
    #     print(stats)
    #     print("schema")
    #     print(schema)
