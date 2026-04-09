"""Fixtures for sharding tests."""

import os
import typing as t

import pytest
from tortoise import Tortoise

from unfazed.conf import UnfazedSettings
from unfazed.core import Unfazed
from unfazed.db.sharding import (
    ConsistentHashShardingStrategy,
    HashShardingStrategy,
    ModuloShardingStrategy,
    RangeShardingStrategy,
    ShardingConfig,
    ShardingStrategyType,
)


@pytest.fixture(scope="session", autouse=True)
def use_test_db() -> t.Generator[None, None, None]:
    """Disable global MySQL bootstrap fixture for sharding unit tests.

    The sharding unit suite is pure logic and should not require a live DB.
    """
    yield

@pytest.fixture(autouse=True)
def reset_tortoise() -> t.Generator:
    """Reset Tortoise ORM state before each test."""
    Tortoise.apps = {}
    Tortoise._inited = False
    yield


@pytest.fixture
def modulo_strategy():
    """Fixture: Modulo sharding strategy with 4 shards."""
    return ModuloShardingStrategy(shard_count=4)


@pytest.fixture
def hash_strategy():
    """Fixture: Hash-based sharding strategy with 4 shards."""
    return HashShardingStrategy(shard_count=4)


@pytest.fixture
def range_strategy():
    """Fixture: Range-based sharding strategy."""
    return RangeShardingStrategy(
        boundaries=[1000, 2000, 3000],
        shard_count=4,
    )


@pytest.fixture
def consistent_hash_strategy():
    """Fixture: Consistent hash sharding strategy."""
    return ConsistentHashShardingStrategy(
        shard_count=4,
        virtual_nodes=160,
    )


@pytest.fixture
def modulo_sharding_config():
    """Fixture: Modulo-based sharding configuration."""
    return ShardingConfig(
        shard_key="user_id",
        shard_count=4,
        strategy_type=ShardingStrategyType.MODULO,
        table_prefix="orders",
    )


@pytest.fixture
def range_sharding_config():
    """Fixture: Range-based sharding configuration."""
    return ShardingConfig(
        shard_key="user_id",
        shard_count=4,
        strategy_type=ShardingStrategyType.RANGE,
        table_prefix="orders",
        range_boundaries=[1000, 2000, 3000],
    )


@pytest.fixture
def hash_sharding_config():
    """Fixture: Hash-based sharding configuration."""
    return ShardingConfig(
        shard_key="username",
        shard_count=4,
        strategy_type=ShardingStrategyType.HASH,
        table_prefix="users",
    )


@pytest.fixture
def consistent_hash_config():
    """Fixture: Consistent hash sharding configuration."""
    return ShardingConfig(
        shard_key="user_id",
        shard_count=4,
        strategy_type=ShardingStrategyType.CONSISTENT_HASH,
        table_prefix="orders",
        virtual_nodes=160,
    )


@pytest.fixture
def mysql_settings():
    """Fixture: MySQL settings for testing."""
    return {
        "DEBUG": True,
        "PROJECT_NAME": "test_sharding",
        "DATABASE": {
            "CONNECTIONS": {
                "default": {
                    "ENGINE": "tortoise.backends.mysql",
                    "CREDENTIALS": {
                        "HOST": os.environ.get("MYSQL_HOST", "localhost"),
                        "PORT": int(os.environ.get("MYSQL_PORT", 3306)),
                        "USER": "root",
                        "PASSWORD": os.environ.get("MYSQL_PASSWORD", "ebay123"),
                        "DATABASE": "test_sharding",
                    },
                }
            }
        },
    }


@pytest.fixture
async def unfazed_app(mysql_settings):
    """Fixture: Setup and teardown Unfazed app with MySQL."""
    app = Unfazed(settings=UnfazedSettings.model_validate(mysql_settings))
    await app.setup()
    yield app
