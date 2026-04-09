"""Exceptions for sharding module."""


class ShardingError(Exception):
    """Base exception for sharding operations."""

    pass


class ShardingConfigError(ShardingError):
    """Raised when sharding configuration is invalid."""

    pass


class ShardingKeyError(ShardingError):
    """Raised when sharding key is missing or invalid."""

    pass


class ShardingStrategyError(ShardingError):
    """Raised when sharding strategy operation fails."""

    pass


class TableNotFoundError(ShardingError):
    """Raised when sharded table cannot be resolved."""

    pass
