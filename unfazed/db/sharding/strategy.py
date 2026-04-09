"""Sharding strategies for different partitioning schemes."""

import bisect
import hashlib
from abc import ABC, abstractmethod
from typing import Any, List, Optional

from .config import ShardingStrategyType
from .exception import ShardingStrategyError


class BaseShardingStrategy(ABC):
    """Abstract base class for sharding strategies."""

    def __init__(self, shard_count: int):
        """Initialize sharding strategy.

        Args:
            shard_count: Total number of shards

        Raises:
            ShardingStrategyError: If shard_count is invalid
        """
        if shard_count < 1:
            raise ShardingStrategyError("shard_count must be >= 1")
        self.shard_count = shard_count

    @abstractmethod
    def resolve(self, shard_key_value: Any) -> int:
        """Resolve shard index from shard key value.

        Args:
            shard_key_value: The value of the shard key field

        Returns:
            The shard index (0-based)

        Raises:
            ShardingStrategyError: If resolution fails
        """
        pass

    @abstractmethod
    def name(self) -> str:
        """Get strategy name."""
        pass


class ModuloShardingStrategy(BaseShardingStrategy):
    """Modulo-based sharding strategy.

    Resolves shard index via: shard_index = value % shard_count

    This is the most common and efficient strategy for uniformly
    distributed numeric keys.

    Example:
        strategy = ModuloShardingStrategy(4)
        strategy.resolve(123)  # Returns 3 (123 % 4)
    """

    def resolve(self, shard_key_value: Any) -> int:
        """Resolve shard index using modulo operation.

        Args:
            shard_key_value: Numeric value to shard

        Returns:
            Shard index (0 to shard_count-1)

        Raises:
            ShardingStrategyError: If value is not numeric
        """
        try:
            value = int(shard_key_value)
            if value < 0:
                raise ShardingStrategyError(
                    f"Modulo sharding requires non-negative values, got {value}"
                )
            return value % self.shard_count
        except (ValueError, TypeError) as e:
            raise ShardingStrategyError(
                f"Cannot resolve modulo sharding for value {shard_key_value}: {e}"
            )

    def name(self) -> str:
        """Get strategy name."""
        return ShardingStrategyType.MODULO.value


class RangeShardingStrategy(BaseShardingStrategy):
    """Range-based sharding strategy.

    Divides data into ranges:
    - shard_0: 0 <= value < boundaries[0]
    - shard_1: boundaries[0] <= value < boundaries[1]
    - ...

    Example:
        strategy = RangeShardingStrategy([1000, 2000, 3000], 4)
        strategy.resolve(500)   # Returns 0
        strategy.resolve(1500)  # Returns 1
        strategy.resolve(5000)  # Returns 3
    """

    def __init__(self, boundaries: List[int], shard_count: int):
        """Initialize range sharding strategy.

        Args:
            boundaries: Sorted list of boundary values
            shard_count: Total number of shards

        Raises:
            ShardingStrategyError: If configuration is invalid
        """
        super().__init__(shard_count)
        if not boundaries:
            raise ShardingStrategyError("boundaries cannot be empty")
        if len(boundaries) != shard_count - 1:
            raise ShardingStrategyError(
                f"boundaries length ({len(boundaries)}) must be shard_count - 1 ({shard_count - 1})"
            )
        if boundaries != sorted(boundaries):
            raise ShardingStrategyError("boundaries must be sorted in ascending order")
        self.boundaries = boundaries

    def resolve(self, shard_key_value: Any) -> int:
        """Resolve shard index using range boundaries.

        Args:
            shard_key_value: Numeric value to shard

        Returns:
            Shard index based on which range the value falls into

        Raises:
            ShardingStrategyError: If value is not numeric
        """
        try:
            value = int(shard_key_value)
        except (ValueError, TypeError) as e:
            raise ShardingStrategyError(
                f"Cannot resolve range sharding for value {shard_key_value}: {e}"
            )

        for i, boundary in enumerate(self.boundaries):
            if value < boundary:
                return i
        return len(self.boundaries)

    def name(self) -> str:
        """Get strategy name."""
        return ShardingStrategyType.RANGE.value


class HashShardingStrategy(BaseShardingStrategy):
    """Hash-based sharding strategy.

    Resolves shard index via: hash(value) % shard_count

    Good for non-numeric keys and better distribution across shards.

    Example:
        strategy = HashShardingStrategy(4)
        strategy.resolve("user_123")  # Returns hash-based index
    """

    def resolve(self, shard_key_value: Any) -> int:
        """Resolve shard index using hash.

        Args:
            shard_key_value: Value to shard (can be any hashable type)

        Returns:
            Shard index (0 to shard_count-1)

        Raises:
            ShardingStrategyError: If value is not hashable
        """
        try:
            hash_value = int(
                hashlib.md5(str(shard_key_value).encode()).hexdigest(), 16
            )
            return hash_value % self.shard_count
        except Exception as e:
            raise ShardingStrategyError(
                f"Cannot resolve hash sharding for value {shard_key_value}: {e}"
            )

    def name(self) -> str:
        """Get strategy name."""
        return ShardingStrategyType.HASH.value


class ConsistentHashShardingStrategy(BaseShardingStrategy):
    """Consistent hash sharding strategy.

    Uses consistent hashing with virtual nodes for better distribution.
    Minimizes data movement when shard count changes.

    Example:
        strategy = ConsistentHashShardingStrategy(4, virtual_nodes=160)
        strategy.resolve("user_123")  # Returns virtual node position % shard_count
    """

    def __init__(self, shard_count: int, virtual_nodes: int = 160):
        """Initialize consistent hash sharding strategy.

        Args:
            shard_count: Total number of shards
            virtual_nodes: Number of virtual nodes per shard (default: 160)

        Raises:
            ShardingStrategyError: If configuration is invalid
        """
        super().__init__(shard_count)
        if virtual_nodes < 1:
            raise ShardingStrategyError("virtual_nodes must be >= 1")
        self.virtual_nodes = virtual_nodes
        self._build_ring()

    def _build_ring(self) -> None:
        """Build the consistent hash ring with virtual nodes."""
        self.ring: dict[int, int] = {}
        for shard_index in range(self.shard_count):
            for i in range(self.virtual_nodes):
                virtual_key = f"shard_{shard_index}_{i}"
                hash_value = int(
                    hashlib.md5(virtual_key.encode()).hexdigest(), 16
                )
                self.ring[hash_value] = shard_index
        self._sorted_ring_keys = sorted(self.ring.keys())

    def resolve(self, shard_key_value: Any) -> int:
        """Resolve shard index using consistent hashing.

        Args:
            shard_key_value: Value to shard

        Returns:
            Shard index

        Raises:
            ShardingStrategyError: If resolution fails
        """
        if not self.ring:
            raise ShardingStrategyError("Consistent hash ring is empty")

        try:
            hash_value = int(
                hashlib.md5(str(shard_key_value).encode()).hexdigest(), 16
            )
            # Find the first node on ring >= hash_value in O(log n).
            idx = bisect.bisect_left(self._sorted_ring_keys, hash_value)
            if idx == len(self._sorted_ring_keys):
                idx = 0
            return self.ring[self._sorted_ring_keys[idx]]
        except Exception as e:
            raise ShardingStrategyError(
                f"Cannot resolve consistent hash sharding for value {shard_key_value}: {e}"
            )

    def name(self) -> str:
        """Get strategy name."""
        return ShardingStrategyType.CONSISTENT_HASH.value


def create_strategy(
    strategy_type: ShardingStrategyType,
    shard_count: int,
    **kwargs: Any,
) -> BaseShardingStrategy:
    """Factory function to create sharding strategy instances.

    Args:
        strategy_type: Type of sharding strategy
        shard_count: Number of shards
        **kwargs: Strategy-specific parameters

    Returns:
        Sharding strategy instance

    Raises:
        ShardingStrategyError: If strategy type is unknown or config is invalid
    """
    if strategy_type == ShardingStrategyType.MODULO:
        return ModuloShardingStrategy(shard_count)
    elif strategy_type == ShardingStrategyType.RANGE:
        boundaries = kwargs.get("boundaries")
        if not boundaries:
            raise ShardingStrategyError("Range strategy requires 'boundaries' parameter")
        return RangeShardingStrategy(boundaries, shard_count)
    elif strategy_type == ShardingStrategyType.HASH:
        return HashShardingStrategy(shard_count)
    elif strategy_type == ShardingStrategyType.CONSISTENT_HASH:
        virtual_nodes = kwargs.get("virtual_nodes", 160)
        return ConsistentHashShardingStrategy(shard_count, virtual_nodes)
    else:
        raise ShardingStrategyError(f"Unknown sharding strategy: {strategy_type}")
