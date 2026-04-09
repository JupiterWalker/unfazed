"""Unit tests for sharding strategies."""

import pytest
import typing as t

from unfazed.db.sharding import (
    ConsistentHashShardingStrategy,
    HashShardingStrategy,
    ModuloShardingStrategy,
    RangeShardingStrategy,
)
from unfazed.db.sharding.exception import ShardingStrategyError


class TestModuloShardingStrategy:
    """Tests for modulo-based sharding strategy."""

    def test_modulo_strategy_creation(self):
        """Test creating modulo sharding strategy."""
        strategy = ModuloShardingStrategy(shard_count=4)
        assert strategy.shard_count == 4
        assert strategy.name() == "modulo"

    def test_modulo_strategy_resolve(self):
        """Test resolving shard indices with modulo strategy."""
        strategy = ModuloShardingStrategy(shard_count=4)

        # Test basic cases
        assert strategy.resolve(0) == 0
        assert strategy.resolve(1) == 1
        assert strategy.resolve(4) == 0  # 4 % 4 = 0
        assert strategy.resolve(5) == 1  # 5 % 4 = 1
        assert strategy.resolve(123) == 3  # 123 % 4 = 3

    def test_modulo_strategy_large_numbers(self):
        """Test modulo strategy with large numbers."""
        strategy = ModuloShardingStrategy(shard_count=100)
        assert strategy.resolve(9999999) == 9999999 % 100

    def test_modulo_strategy_string_numbers(self):
        """Test modulo strategy with string number inputs."""
        strategy = ModuloShardingStrategy(shard_count=4)
        assert strategy.resolve("123") == 3  # "123" -> 123 % 4

    def test_modulo_strategy_negative_numbers(self):
        """Test modulo strategy rejects negative numbers."""
        strategy = ModuloShardingStrategy(shard_count=4)
        with pytest.raises(ShardingStrategyError):
            strategy.resolve(-1)

    def test_modulo_strategy_invalid_input(self):
        """Test modulo strategy rejects invalid input."""
        strategy = ModuloShardingStrategy(shard_count=4)
        with pytest.raises(ShardingStrategyError):
            strategy.resolve("invalid")

    def test_modulo_strategy_invalid_shard_count(self):
        """Test modulo strategy rejects invalid shard count."""
        with pytest.raises(ShardingStrategyError):
            ModuloShardingStrategy(shard_count=0)

        with pytest.raises(ShardingStrategyError):
            ModuloShardingStrategy(shard_count=-1)


class TestRangeShardingStrategy:
    """Tests for range-based sharding strategy."""

    def test_range_strategy_creation(self):
        """Test creating range sharding strategy."""
        strategy = RangeShardingStrategy(
            boundaries=[1000, 2000, 3000],
            shard_count=4,
        )
        assert strategy.shard_count == 4
        assert strategy.name() == "range"
        assert strategy.boundaries == [1000, 2000, 3000]

    def test_range_strategy_resolve(self):
        """Test resolving shard indices with range strategy."""
        strategy = RangeShardingStrategy(
            boundaries=[1000, 2000, 3000],
            shard_count=4,
        )

        # Shard 0: 0 <= value < 1000
        assert strategy.resolve(0) == 0
        assert strategy.resolve(999) == 0

        # Shard 1: 1000 <= value < 2000
        assert strategy.resolve(1000) == 1
        assert strategy.resolve(1999) == 1

        # Shard 2: 2000 <= value < 3000
        assert strategy.resolve(2000) == 2
        assert strategy.resolve(2999) == 2

        # Shard 3: value >= 3000
        assert strategy.resolve(3000) == 3
        assert strategy.resolve(5000) == 3

    def test_range_strategy_unsorted_boundaries(self):
        """Test range strategy rejects unsorted boundaries."""
        with pytest.raises(ShardingStrategyError):
            RangeShardingStrategy(
                boundaries=[2000, 1000, 3000],
                shard_count=4,
            )

    def test_range_strategy_invalid_boundary_count(self):
        """Test range strategy validates boundary count."""
        with pytest.raises(ShardingStrategyError):
            RangeShardingStrategy(
                boundaries=[1000, 2000],  # 2 boundaries for 4 shards (need 3)
                shard_count=4,
            )

    def test_range_strategy_string_numbers(self):
        """Test range strategy with string number inputs."""
        strategy = RangeShardingStrategy(
            boundaries=[1000, 2000, 3000],
            shard_count=4,
        )
        assert strategy.resolve("1500") == 1


class TestHashShardingStrategy:
    """Tests for hash-based sharding strategy."""

    def test_hash_strategy_creation(self):
        """Test creating hash sharding strategy."""
        strategy = HashShardingStrategy(shard_count=4)
        assert strategy.shard_count == 4
        assert strategy.name() == "hash"

    def test_hash_strategy_consistency(self):
        """Test hash strategy returns consistent results."""
        strategy = HashShardingStrategy(shard_count=4)

        # Same input should always return same shard
        result1 = strategy.resolve("user_123")
        result2 = strategy.resolve("user_123")
        assert result1 == result2
        assert 0 <= result1 < 4

    def test_hash_strategy_distribution(self):
        """Test hash strategy distributes values across shards."""
        strategy = HashShardingStrategy(shard_count=4)

        # Test with different values
        results = set()
        for i in range(100):
            shard = strategy.resolve(f"user_{i}")
            results.add(shard)
            assert 0 <= shard < 4

        # Should use multiple shards for diverse inputs
        assert len(results) > 1

    def test_hash_strategy_various_types(self):
        """Test hash strategy handles various input types."""
        strategy = HashShardingStrategy(shard_count=4)

        # String
        s1 = strategy.resolve("string_key")
        assert 0 <= s1 < 4

        # Integer (converted to string)
        s2 = strategy.resolve(12345)
        assert 0 <= s2 < 4

        # UUID-like string
        s3 = strategy.resolve("550e8400-e29b-41d4-a716-446655440000")
        assert 0 <= s3 < 4


class TestConsistentHashShardingStrategy:
    """Tests for consistent hash sharding strategy."""

    def test_consistent_hash_creation(self):
        """Test creating consistent hash sharding strategy."""
        strategy = ConsistentHashShardingStrategy(
            shard_count=4,
            virtual_nodes=160,
        )
        assert strategy.shard_count == 4
        assert strategy.virtual_nodes == 160
        assert strategy.name() == "consistent_hash"

    def test_consistent_hash_consistency(self):
        """Test consistent hash returns consistent results."""
        strategy = ConsistentHashShardingStrategy(shard_count=4)

        # Same input should always return same shard
        result1 = strategy.resolve("user_123")
        result2 = strategy.resolve("user_123")
        assert result1 == result2

    def test_consistent_hash_distribution(self):
        """Test consistent hash distributes values."""
        strategy = ConsistentHashShardingStrategy(shard_count=4)

        results = set()
        for i in range(100):
            shard = strategy.resolve(f"user_{i}")
            results.add(shard)
            assert 0 <= shard < 4

        # Should use multiple shards
        assert len(results) > 1

    def test_consistent_hash_with_different_virtual_nodes(self):
        """Test consistent hash with different virtual node counts."""
        strategy1 = ConsistentHashShardingStrategy(shard_count=4, virtual_nodes=10)
        strategy2 = ConsistentHashShardingStrategy(shard_count=4, virtual_nodes=160)

        # Both should be valid
        result1 = strategy1.resolve("test_key")
        result2 = strategy2.resolve("test_key")
        assert result1 is not None
        assert result2 is not None


class TestStrategyFactory:
    """Tests for sharding strategy factory function."""

    def test_create_modulo_strategy(self):
        """Test creating modulo strategy via factory."""
        from unfazed.db.sharding import create_strategy
        from unfazed.db.sharding.config import ShardingStrategyType

        strategy = create_strategy(ShardingStrategyType.MODULO, shard_count=4)
        assert isinstance(strategy, ModuloShardingStrategy)

    def test_create_range_strategy(self):
        """Test creating range strategy via factory."""
        from unfazed.db.sharding import create_strategy
        from unfazed.db.sharding.config import ShardingStrategyType

        strategy = create_strategy(
            ShardingStrategyType.RANGE,
            shard_count=4,
            boundaries=[1000, 2000, 3000],
        )
        assert isinstance(strategy, RangeShardingStrategy)

    def test_create_hash_strategy(self):
        """Test creating hash strategy via factory."""
        from unfazed.db.sharding import create_strategy
        from unfazed.db.sharding.config import ShardingStrategyType

        strategy = create_strategy(ShardingStrategyType.HASH, shard_count=4)
        assert isinstance(strategy, HashShardingStrategy)

    def test_create_consistent_hash_strategy(self):
        """Test creating consistent hash strategy via factory."""
        from unfazed.db.sharding import create_strategy
        from unfazed.db.sharding.config import ShardingStrategyType

        strategy = create_strategy(
            ShardingStrategyType.CONSISTENT_HASH,
            shard_count=4,
            virtual_nodes=160,
        )
        assert isinstance(strategy, ConsistentHashShardingStrategy)

    def test_factory_invalid_strategy(self):
        """Test factory rejects invalid strategy type."""
        from unfazed.db.sharding import create_strategy

        with pytest.raises(ShardingStrategyError):
            create_strategy(t.cast(t.Any, "invalid_strategy"), shard_count=4)
