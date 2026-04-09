"""Unit tests for sharding resolver."""

import pytest

from unfazed.db.sharding import (
    ShardingConfig,
    ShardingMetadata,
    ShardingResolver,
    ShardingResolverRegistry,
    ShardingStrategyType,
)
from unfazed.db.sharding.exception import ShardingStrategyError, TableNotFoundError


class TestShardingResolver:
    """Tests for ShardingResolver."""

    def test_resolver_creation(self):
        """Test creating sharding resolver."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)
        assert resolver.config == config
        assert resolver.strategy is not None

    def test_resolve_shard_index(self):
        """Test resolving shard index."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        # Test modulo strategy
        assert resolver.resolve_shard_index(0) == 0
        assert resolver.resolve_shard_index(1) == 1
        assert resolver.resolve_shard_index(4) == 0
        assert resolver.resolve_shard_index(123) == 3

    def test_resolve_table_name(self):
        """Test resolving table name."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        # Test table name generation
        assert resolver.resolve_table_name(0) == "orders_0"
        assert resolver.resolve_table_name(1) == "orders_1"
        assert resolver.resolve_table_name(5) == "orders_1"
        assert resolver.resolve_table_name(123) == "orders_3"

    def test_resolve_table_name_custom_format(self):
        """Test resolving table name with custom suffix format."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
            table_suffix_format="_shard_{shard_index}",
        )
        resolver = ShardingResolver(config)

        assert resolver.resolve_table_name(0) == "orders_shard_0"
        assert resolver.resolve_table_name(1) == "orders_shard_1"

    def test_resolve_metadata(self):
        """Test resolving sharding metadata."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        metadata = resolver.resolve_metadata(123, "Order")
        assert isinstance(metadata, ShardingMetadata)
        assert metadata.model_name == "Order"
        assert metadata.shard_key == "user_id"
        assert metadata.shard_value == 123
        assert metadata.target_table == "orders_3"
        assert metadata.shard_index == 3

    def test_get_all_table_names(self):
        """Test listing all shard table names."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        tables = resolver.get_all_table_names()
        assert tables == ["orders_0", "orders_1", "orders_2", "orders_3"]

    def test_cache_functionality(self):
        """Test resolver caching."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        # First call
        table1 = resolver.resolve_table_name(123)

        # Check cache
        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] == 1
        assert 123 in cache_info["cached_values"]

        # Second call should use cache
        table2 = resolver.resolve_table_name(123)
        assert table1 == table2

        # Cache size should not increase
        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] == 1

    def test_clear_cache(self):
        """Test clearing resolver cache."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        # Populate cache
        resolver.resolve_table_name(123)
        resolver.resolve_table_name(456)

        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] == 2

        # Clear cache
        resolver.clear_cache()
        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] == 0

    def test_range_strategy_resolver(self):
        """Test resolver with range sharding strategy."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            strategy_type=ShardingStrategyType.RANGE,
            table_prefix="orders",
            range_boundaries=[1000, 2000, 3000],
        )
        resolver = ShardingResolver(config)

        assert resolver.resolve_table_name(0) == "orders_0"
        assert resolver.resolve_table_name(1000) == "orders_1"
        assert resolver.resolve_table_name(2500) == "orders_2"
        assert resolver.resolve_table_name(5000) == "orders_3"

    def test_hash_strategy_resolver(self):
        """Test resolver with hash sharding strategy."""
        config = ShardingConfig(
            shard_key="username",
            shard_count=4,
            strategy_type=ShardingStrategyType.HASH,
            table_prefix="users",
        )
        resolver = ShardingResolver(config)

        # Should handle string values
        table1 = resolver.resolve_table_name("alice")
        assert table1.startswith("users_")
        assert 0 <= resolver.resolve_shard_index("alice") < 4


class TestShardingResolverRegistry:
    """Tests for ShardingResolverRegistry."""

    def test_registry_creation(self):
        """Test creating resolver registry."""
        registry = ShardingResolverRegistry()
        assert registry._resolvers == {}

    def test_register_resolver(self):
        """Test registering resolver."""
        registry = ShardingResolverRegistry()
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        registry.register("Order", resolver)
        assert registry.has("Order")
        assert registry.get("Order") == resolver

    def test_get_resolver(self):
        """Test retrieving resolver."""
        registry = ShardingResolverRegistry()
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        registry.register("Order", resolver)
        retrieved = registry.get("Order")
        assert retrieved == resolver

    def test_get_nonexistent_resolver(self):
        """Test retrieving non-existent resolver returns None."""
        registry = ShardingResolverRegistry()
        assert registry.get("NonExistent") is None

    def test_unregister_resolver(self):
        """Test unregistering resolver."""
        registry = ShardingResolverRegistry()
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        registry.register("Order", resolver)
        assert registry.has("Order")

        result = registry.unregister("Order")
        assert result is True
        assert not registry.has("Order")

    def test_unregister_nonexistent(self):
        """Test unregistering non-existent resolver returns False."""
        registry = ShardingResolverRegistry()
        result = registry.unregister("NonExistent")
        assert result is False

    def test_list_models(self):
        """Test listing all registered models."""
        registry = ShardingResolverRegistry()
        config1 = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        config2 = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="payments",
        )

        resolver1 = ShardingResolver(config1)
        resolver2 = ShardingResolver(config2)

        registry.register("Order", resolver1)
        registry.register("Payment", resolver2)

        models = registry.list_models()
        assert set(models) == {"Order", "Payment"}

    def test_clear_registry(self):
        """Test clearing the registry."""
        registry = ShardingResolverRegistry()
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )
        resolver = ShardingResolver(config)

        registry.register("Order", resolver)
        assert registry.has("Order")

        registry.clear()
        assert not registry.has("Order")
        assert registry.list_models() == []
