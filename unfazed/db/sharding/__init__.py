"""Database sharding module for Unfazed framework.

This module provides comprehensive support for horizontal data partitioning
(sharding) with multiple strategies:

- Modulo-based sharding: shard_index = value % shard_count
- Range-based sharding: Value ranges map to different shards
- Hash-based sharding: Hash function distributes values
- Consistent hashing: Minimizes data movement on shard changes

Key Components:
- ShardingConfig: Configuration for table sharding
- ShardingStrategy: Abstract strategy for shard resolution
- ShardingResolver: Maps shard keys to table names and indices
- ShardingMixin: Adds sharding support to Tortoise ORM models

Example:
    from unfazed.db.sharding import ShardingConfig, ShardingMixin, ModuloShardingStrategy
    from tortoise import Model, fields

    class Order(Model, ShardingMixin):
        _sharding_config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        id = fields.IntField(primary_key=True)
        user_id = fields.IntField()
        amount = fields.DecimalField(max_digits=10, decimal_places=2)

    # Use sharding:
    table_name = Order.resolve_shard_table(user_id=123)  # "orders_3"
    resolver = Order.get_sharding_resolver()
    all_tables = resolver.get_all_table_names()  # ["orders_0", "orders_1", ...]
"""

from .config import ShardingConfig, ShardingMetadata, ShardingModel, ShardingStrategyType
from .exception import (
    ShardingConfigError,
    ShardingError,
    ShardingKeyError,
    ShardingStrategyError,
    TableNotFoundError,
)
from .migrator import ShardingMigrator
from .model import ShardingMixin, ShardingQuerySet, create_sharded_model, get_sharding_registry
from .resolver import ShardingResolver, ShardingResolverRegistry
from .strategy import (
    BaseShardingStrategy,
    ConsistentHashShardingStrategy,
    HashShardingStrategy,
    ModuloShardingStrategy,
    RangeShardingStrategy,
    create_strategy,
)

__all__ = [
    # Config
    "ShardingConfig",
    "ShardingMetadata",
    "ShardingModel",
    "ShardingStrategyType",
    # Exceptions
    "ShardingError",
    "ShardingConfigError",
    "ShardingKeyError",
    "ShardingStrategyError",
    "TableNotFoundError",
    # Strategies
    "BaseShardingStrategy",
    "ModuloShardingStrategy",
    "RangeShardingStrategy",
    "HashShardingStrategy",
    "ConsistentHashShardingStrategy",
    "create_strategy",
    # Resolver
    "ShardingResolver",
    "ShardingResolverRegistry",
    # Model
    "ShardingMixin",
    "ShardingQuerySet",
    "create_sharded_model",
    "get_sharding_registry",
    "ShardingMigrator",
]
