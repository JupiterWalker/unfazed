"""Comprehensive functional tests for sharding functionality."""

import pytest

from unfazed.db.sharding import (
    ConsistentHashShardingStrategy,
    HashShardingStrategy,
    ModuloShardingStrategy,
    RangeShardingStrategy,
    ShardingConfig,
    ShardingResolver,
    ShardingStrategyType,
    create_strategy,
)


class TestComprehensiveShardingFlow:
    """Comprehensive tests covering complete sharding workflows."""

    def test_scenario_e_commerce_orders(self):
        """Test realistic e-commerce order sharding scenario."""
        # Scenario: Sharding orders by user_id with modulo strategy
        # Users: 1-10000, Shards: 100 tables

        config = ShardingConfig(
            shard_key="user_id",
            shard_count=100,
            strategy_type=ShardingStrategyType.MODULO,
            table_prefix="orders",
            db_connection="mysql_orders_db",
        )

        resolver = ShardingResolver(config)

        # Test various user IDs
        test_cases = [
            (1, "orders_1"),
            (100, "orders_0"),
            (999, "orders_99"),
            (5000, "orders_0"),  # 5000 % 100
        ]

        for user_id, expected_table in test_cases:
            assert resolver.resolve_table_name(user_id) == expected_table

        # All tables should be accessible
        all_tables = resolver.get_all_table_names()
        assert len(all_tables) == 100
        assert all_tables[0] == "orders_0"
        assert all_tables[99] == "orders_99"

    def test_scenario_time_series_data(self):
        """Test time-series data sharding with range strategy."""
        # Scenario: Log data sharded by timestamp ranges per month
        # 12 months = 12 shards

        config = ShardingConfig(
            shard_key="timestamp",
            shard_count=12,
            strategy_type=ShardingStrategyType.RANGE,
            table_prefix="event_logs",
            range_boundaries=[
                1000000,  # Jan -> Feb
                2000000,  # Feb -> Mar
                3000000,  # Mar -> Apr
                4000000,  # Apr -> May
                5000000,  # May -> Jun
                6000000,  # Jun -> Jul
                7000000,  # Jul -> Aug
                8000000,  # Aug -> Sep
                9000000,  # Sep -> Oct
                10000000,  # Oct -> Nov
                11000000,  # Nov -> Dec
            ],
        )

        resolver = ShardingResolver(config)

        # Early dates -> first shard
        assert resolver.resolve_shard_index(999999) == 0
        # Mid-year -> middle shard
        assert resolver.resolve_shard_index(5500000) == 5
        # Late year -> last shard
        assert resolver.resolve_shard_index(12000000) == 11

    def test_scenario_string_based_sharding(self):
        """Test hash-based sharding for string keys."""
        # Scenario: Share user profiles by email/username

        config = ShardingConfig(
            shard_key="email",
            shard_count=16,
            strategy_type=ShardingStrategyType.HASH,
            table_prefix="user_profiles",
        )

        resolver = ShardingResolver(config)

        emails = [
            "alice@example.com",
            "bob@example.com",
            "charlie@example.com",
            "diana@example.com",
        ]

        shards = set()
        for email in emails:
            shard = resolver.resolve_shard_index(email)
            table = resolver.resolve_table_name(email)
            shards.add(shard)
            assert 0 <= shard < 16
            assert table.startswith("user_profiles_")

        # Should distribute across multiple shards
        assert len(shards) > 1

    def test_scenario_consistent_hashing_expansion(self):
        """Test consistent hashing for scalable sharding."""
        # Scenario: Start with 4 shards, potentially expand to more

        config = ShardingConfig(
            shard_key="session_id",
            shard_count=4,
            strategy_type=ShardingStrategyType.CONSISTENT_HASH,
            table_prefix="sessions",
            virtual_nodes=160,
        )

        resolver = ShardingResolver(config)

        session_ids = [f"session_{i}" for i in range(100)]
        original_mappings = {}

        # Record original mappings
        for sid in session_ids:
            original_mappings[sid] = resolver.resolve_shard_index(sid)

        # Verify consistency
        for sid in session_ids:
            current_shard = resolver.resolve_shard_index(sid)
            assert current_shard == original_mappings[sid]


class TestShardingMetadata:
    """Tests for sharding metadata tracking."""

    def test_metadata_generation(self):
        """Test generating sharding metadata."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="orders",
        )

        resolver = ShardingResolver(config)
        metadata = resolver.resolve_metadata(123, "Order")

        assert metadata.model_name == "Order"
        assert metadata.shard_key == "user_id"
        assert metadata.shard_value == 123
        assert metadata.target_table == "orders_3"
        assert metadata.shard_index == 3

    def test_metadata_batch_operations(self):
        """Test metadata for batch operations."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=8,
            table_prefix="payments",
        )

        resolver = ShardingResolver(config)

        user_ids = [100, 101, 102, 103]
        metadata_list = [
            resolver.resolve_metadata(uid, "Payment") for uid in user_ids
        ]

        # Should have metadata for each
        assert len(metadata_list) == 4

        # Each should have consistent routing
        for i, uid in enumerate(user_ids):
            assert metadata_list[i].shard_value == uid
            assert metadata_list[i].model_name == "Payment"


class TestPerformanceCharacteristics:
    """Tests for performance characteristics of sharding strategies."""

    def test_modulo_performance_characteristics(self):
        """Test modulo sharding performance."""
        strategy = ModuloShardingStrategy(shard_count=10)

        # Modulo should be O(1) - test with various sizes
        import time

        start = time.time()
        for i in range(1000000):
            strategy.resolve(i)
        duration = time.time() - start

        # Should complete very quickly (< 1 second)
        assert duration < 1.0

    def test_hash_performance_characteristics(self):
        """Test hash sharding performance."""
        strategy = HashShardingStrategy(shard_count=10)

        import time

        start = time.time()
        for i in range(100000):  # Fewer iterations due to hash overhead
            strategy.resolve(f"key_{i}")
        duration = time.time() - start

        # Should still be reasonable
        assert duration < 2.0

    def test_consistent_hash_performance_characteristics(self):
        """Test consistent hash performance."""
        strategy = ConsistentHashShardingStrategy(shard_count=10)

        import time

        start = time.time()
        for i in range(100000):
            strategy.resolve(f"key_{i}")
        duration = time.time() - start

        # Should complete in reasonable time
        assert duration < 3.0

    def test_range_performance_characteristics(self):
        """Test range sharding performance."""
        strategy = RangeShardingStrategy(
            boundaries=list(range(1000, 100000, 9000)),
            shard_count=12,
        )

        import time

        start = time.time()
        for i in range(100000):
            strategy.resolve(i * 10)
        duration = time.time() - start

        # Range lookup should be efficient
        assert duration < 2.0


class TestStrategyComparison:
    """Compare different sharding strategies."""

    def test_distribution_analysis(self):
        """Analyze distribution across strategies."""
        num_keys = 1000
        shard_count = 10

        strategies = {
            "modulo": ModuloShardingStrategy(shard_count),
            "hash": HashShardingStrategy(shard_count),
            "consistent_hash": ConsistentHashShardingStrategy(shard_count),
        }

        for strategy_name, strategy in strategies.items():
            distribution = {}

            for i in range(num_keys):
                shard = strategy.resolve(i)
                if shard not in distribution:
                    distribution[shard] = 0
                distribution[shard] += 1

            # Check distribution statistics
            counts = list(distribution.values())
            avg_count = sum(counts) / len(counts)
            std_dev = (
                sum((c - avg_count) ** 2 for c in counts) / len(counts)
            ) ** 0.5

            print(f"{strategy_name}: avg={avg_count:.1f}, stddev={std_dev:.2f}")

            # All strategies should distribute reasonably well
            assert len(distribution) > 1  # Use multiple shards

    def test_collision_analysis(self):
        """Analyze collisions and load balancing."""
        shard_count = 4
        test_values = list(range(1, 101))

        modulo_strategy = ModuloShardingStrategy(shard_count)
        hash_strategy = HashShardingStrategy(shard_count)

        modulo_dist = {}
        hash_dist = {}

        for val in test_values:
            modulo_shard = modulo_strategy.resolve(val)
            hash_shard = hash_strategy.resolve(val)

            modulo_dist[modulo_shard] = modulo_dist.get(modulo_shard, 0) + 1
            hash_dist[hash_shard] = hash_dist.get(hash_shard, 0) + 1

        # Modulo should be perfectly balanced for sequential numbers
        modulo_values = list(modulo_dist.values())
        assert max(modulo_values) - min(modulo_values) <= 1

        # Hash should also be reasonably balanced
        hash_values = list(hash_dist.values())
        assert len(hash_values) > 1


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_shard_configuration(self):
        """Test sharding with single shard (degenerate case)."""
        config = ShardingConfig(
            shard_key="id",
            shard_count=1,
            table_prefix="data",
        )

        resolver = ShardingResolver(config)

        # All should map to shard 0
        assert resolver.resolve_shard_index(0) == 0
        assert resolver.resolve_shard_index(999999) == 0

    def test_large_shard_count(self):
        """Test with large number of shards."""
        config = ShardingConfig(
            shard_key="id",
            shard_count=1000,
            table_prefix="data",
        )

        resolver = ShardingResolver(config)
        tables = resolver.get_all_table_names()

        assert len(tables) == 1000
        assert tables[0] == "data_0"
        assert tables[999] == "data_999"

    def test_zero_shard_key_value(self):
        """Test with zero as shard key."""
        config = ShardingConfig(
            shard_key="id",
            shard_count=4,
            table_prefix="data",
        )

        resolver = ShardingResolver(config)
        assert resolver.resolve_shard_index(0) == 0
        assert resolver.resolve_table_name(0) == "data_0"

    def test_negative_prevention(self):
        """Test that negative values are handled appropriately."""
        strategy = ModuloShardingStrategy(shard_count=4)

        from unfazed.db.sharding.exception import ShardingStrategyError

        with pytest.raises(ShardingStrategyError):
            strategy.resolve(-1)

    def test_empty_range_boundaries(self):
        """Test that range strategy validates boundaries."""
        from unfazed.db.sharding.exception import ShardingStrategyError

        with pytest.raises(ShardingStrategyError):
            RangeShardingStrategy(boundaries=[], shard_count=1)
