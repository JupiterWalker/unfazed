"""Sharding resolver for determining shard-specific table names."""

from typing import Any, Dict, Optional

from .config import ShardingConfig, ShardingMetadata, ShardingStrategyType
from .exception import ShardingKeyError, ShardingStrategyError, TableNotFoundError
from .strategy import BaseShardingStrategy, create_strategy


class ShardingResolver:
    """Resolves target table names based on shard key values.

    Responsible for:
    - Mapping shard key values to shard indices
    - Generating sharded table names
    - Tracking sharding metadata

    Example:
        resolver = ShardingResolver(config)
        table_name = resolver.resolve_table("user_123")
        # Returns "user_orders_3" for modulo strategy with 4 shards
    """

    def __init__(self, config: ShardingConfig):
        """Initialize sharding resolver.

        Args:
            config: ShardingConfig instance

        Raises:
            ShardingStrategyError: If strategy initialization fails
        """
        self.config = config
        self.strategy = create_strategy(
            config.strategy_type,
            config.shard_count,
            boundaries=config.range_boundaries,
            virtual_nodes=config.virtual_nodes,
        )
        self._cache: Dict[Any, tuple[int, str]] = {}

    def resolve_shard_index(self, shard_key_value: Any) -> int:
        """Resolve shard index from shard key value.

        Args:
            shard_key_value: Value of the shard key field

        Returns:
            Shard index (0-based)

        Raises:
            ShardingStrategyError: If resolution fails
        """
        # Check cache first
        if shard_key_value in self._cache:
            return self._cache[shard_key_value][0]

        shard_index = self.strategy.resolve(shard_key_value)

        if shard_index < 0 or shard_index >= self.config.shard_count:
            raise ShardingStrategyError(
                f"Invalid shard index {shard_index} (expected 0-{self.config.shard_count - 1})"
            )

        return shard_index

    def resolve_table_name(self, shard_key_value: Any) -> str:
        """Resolve target table name for a shard key value.

        Args:
            shard_key_value: Value of the shard key field

        Returns:
            Target table name

        Raises:
            ShardingStrategyError: If resolution fails
        """
        # Check cache first
        if shard_key_value in self._cache:
            return self._cache[shard_key_value][1]

        shard_index = self.resolve_shard_index(shard_key_value)
        table_name = self._build_table_name(shard_index)

        # Cache the result
        self._cache[shard_key_value] = (shard_index, table_name)

        return table_name

    def resolve_metadata(self, shard_key_value: Any, model_name: str) -> ShardingMetadata:
        """Get complete metadata for a sharded operation.

        Args:
            shard_key_value: Value of the shard key field
            model_name: Name of the model

        Returns:
            ShardingMetadata instance

        Raises:
            ShardingStrategyError: If resolution fails
        """
        shard_index = self.resolve_shard_index(shard_key_value)
        table_name = self.resolve_table_name(shard_key_value)

        return ShardingMetadata(
            model_name=model_name,
            shard_key=self.config.shard_key,
            shard_value=shard_key_value,
            target_table=table_name,
            shard_index=shard_index,
        )

    def _build_table_name(self, shard_index: int) -> str:
        """Build table name for given shard index.

        Args:
            shard_index: Shard index

        Returns:
            Table name with shard suffix

        Raises:
            TableNotFoundError: If table name cannot be built
        """
        if shard_index < 0 or shard_index >= self.config.shard_count:
            raise TableNotFoundError(
                f"Invalid shard index {shard_index} (expected 0-{self.config.shard_count - 1})"
            )

        suffix = self.config.table_suffix_format.format(shard_index=shard_index)
        return f"{self.config.table_prefix}{suffix}"

    def get_all_table_names(self) -> list[str]:
        """Get list of all sharded table names.

        Returns:
            List of all table names for this sharding configuration
        """
        return [self._build_table_name(i) for i in range(self.config.shard_count)]

    def clear_cache(self) -> None:
        """Clear internal cache of resolved values."""
        self._cache.clear()

    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache info
        """
        return {
            "strategy": self.strategy.name(),
            "shard_count": self.config.shard_count,
            "cache_size": len(self._cache),
            "cached_values": list(self._cache.keys()),
        }


class ShardingResolverRegistry:
    """Registry for multiple sharding resolvers.

    Manages resolvers for different sharded models.

    Example:
        registry = ShardingResolverRegistry()
        registry.register("Order", resolver)
        resolver = registry.get("Order")
    """

    def __init__(self):
        """Initialize registry."""
        self._resolvers: Dict[str, ShardingResolver] = {}

    def register(self, model_name: str, resolver: ShardingResolver) -> None:
        """Register a sharding resolver for a model.

        Args:
            model_name: Name of the model
            resolver: ShardingResolver instance
        """
        self._resolvers[model_name] = resolver

    def get(self, model_name: str) -> Optional[ShardingResolver]:
        """Get sharding resolver for a model.

        Args:
            model_name: Name of the model

        Returns:
            ShardingResolver or None if not registered
        """
        return self._resolvers.get(model_name)

    def has(self, model_name: str) -> bool:
        """Check if resolver is registered for model.

        Args:
            model_name: Name of the model

        Returns:
            True if registered, False otherwise
        """
        return model_name in self._resolvers

    def unregister(self, model_name: str) -> bool:
        """Unregister a resolver.

        Args:
            model_name: Name of the model

        Returns:
            True if was registered, False otherwise
        """
        if model_name in self._resolvers:
            del self._resolvers[model_name]
            return True
        return False

    def list_models(self) -> list[str]:
        """List all registered model names.

        Returns:
            List of model names
        """
        return list(self._resolvers.keys())

    def clear(self) -> None:
        """Clear all registered resolvers."""
        self._resolvers.clear()
