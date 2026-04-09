"""Sharding configuration model."""

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class ShardingStrategyType(str, Enum):
    """Supported sharding strategy types."""

    MODULO = "modulo"  # Field value % shard_count
    RANGE = "range"  # Value range based sharding
    HASH = "hash"  # Hash-based sharding
    CONSISTENT_HASH = "consistent_hash"  # Consistent hash sharding


class ShardingConfig(BaseModel):
    """Configuration for table sharding.

    Example:
        ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            strategy_type="modulo",
            table_prefix="user_orders",
            db_connection="default"
        )
    """

    shard_key: str = Field(
        ..., description="Field name used as sharding key (usually an ID field)"
    )
    shard_count: int = Field(
        ..., ge=1, description="Number of shards to distribute data across"
    )
    strategy_type: ShardingStrategyType = Field(
        default=ShardingStrategyType.MODULO,
        description="Sharding strategy type",
    )
    table_prefix: str = Field(
        ..., description="Prefix for sharded table names (e.g., 'user_orders' -> 'user_orders_0', 'user_orders_1')"
    )
    db_connection: str = Field(
        default="default", description="Database connection name from Database config"
    )
    table_suffix_format: str = Field(
        default="_{shard_index}",
        description="Format string for table suffix (e.g., '_{shard_index}' -> table_prefix_0, table_prefix_1)",
    )
    # For range strategy
    range_boundaries: Optional[List[int]] = Field(
        default=None,
        description="Boundary values for range-based sharding (e.g., [1000, 2000, 3000])",
    )
    # For consistent hash strategy
    virtual_nodes: Optional[int] = Field(
        default=None, description="Number of virtual nodes for consistent hashing"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata for the model"
    )

    @field_validator("shard_count")
    @classmethod
    def validate_shard_count(cls, v: int) -> int:
        """Validate shard count."""
        if v < 1 or v > 10000:
            raise ValueError("shard_count must be between 1 and 10000")
        return v

    @field_validator("shard_key")
    @classmethod
    def validate_shard_key(cls, v: str) -> str:
        """Validate shard key."""
        if not v or not v.replace("_", "").isalnum():
            raise ValueError("shard_key must be a valid identifier")
        return v


class ShardingModel(BaseModel):
    """Configuration for a model that supports sharding."""

    sharding_config: ShardingConfig
    model_name: str = Field(..., description="Name of the model class")
    base_table_name: str = Field(
        ..., description="Original table name before sharding"
    )


class ShardingMetadata(BaseModel):
    """Metadata for sharded operations."""

    model_name: str
    shard_key: str
    shard_value: Union[int, str]
    target_table: str
    shard_index: int
