"""Shard table migration/synchronization helpers.

This module integrates sharding metadata with schema operations so that
Aerich actions (init-db / upgrade / downgrade) can keep every physical
shard table in sync.
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

import tortoise
from tortoise.models import Model

from .model import ShardingMixin
from .router import _MetaRouter


class ShardingMigrator:
    """Synchronize physical shard tables for all registered sharded models."""

    @classmethod
    def get_sharded_models(cls) -> List[Type[Model]]:
        """Collect all loaded Tortoise models that have sharding enabled."""
        models: List[Type[Model]] = []

        for app_models in tortoise.Tortoise.apps.values():
            for model in app_models.values():
                if not isinstance(model, type):
                    continue
                if not issubclass(model, Model):
                    continue
                if not issubclass(model, ShardingMixin):
                    continue
                if not getattr(model, "_sharding_config", None):
                    continue
                models.append(model)

        return models

    @classmethod
    def _build_create_table_sql(cls, model: Type[Model], table_name: str, safe: bool) -> str:
        """Build CREATE TABLE SQL for a shard table using Tortoise schema generator."""
        db = model._meta.db
        generator = db.schema_generator(db)

        with _MetaRouter(model, table_name):
            table_sql_info: Dict[str, Any] = generator._get_table_sql(model, safe=safe)

        return table_sql_info["table_creation_string"]

    @classmethod
    async def sync_model_shards(cls, model: Type[Model], safe: bool = True) -> List[str]:
        """Ensure all shard tables exist for a specific sharded model.

        Returns:
            List of shard tables that were checked/created.
        """
        db = model._meta.db
        tables = model.get_all_shard_tables()

        for table_name in tables:
            sql = cls._build_create_table_sql(model, table_name, safe=safe)
            await db.execute_script(sql)

        return tables

    @classmethod
    async def sync_all_shards(cls, safe: bool = True) -> Dict[str, List[str]]:
        """Sync shard tables for every discovered sharded model.

        Returns:
            Mapping: model name -> shard table list
        """
        result: Dict[str, List[str]] = {}

        for model in cls.get_sharded_models():
            tables = await cls.sync_model_shards(model, safe=safe)
            result[model.__name__] = tables

        return result
