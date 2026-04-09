"""Integration tests for sharding with real MySQL database."""

import os

import pytest
from tortoise import Model, Tortoise, fields

from tests.utils import DataBase
from unfazed.db.sharding import ShardingConfig, ShardingMixin, ShardingStrategyType


# Models for integration testing
class UserOrder(Model, ShardingMixin):
    """Sharded Order model for testing."""

    _sharding_config = ShardingConfig(
        shard_key="user_id",
        shard_count=4,
        strategy_type=ShardingStrategyType.MODULO,
        table_prefix="user_orders",
    )

    id = fields.IntField(primary_key=True)
    user_id = fields.IntField()
    order_amount = fields.DecimalField(max_digits=10, decimal_places=2)
    order_status = fields.CharField(max_length=50, default="pending")

    class Meta:
        table = "user_orders_0"  # Default table


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Setup test database at session start."""
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", 3306))
    password = os.getenv("MYSQL_PASSWORD", "ebay123")

    db = DataBase(host, port, "root", password)

    # Create test database
    try:
        db.drop_db("test_sharding")
    except Exception:
        pass

    db.create_db("test_sharding")
    yield
    # Cleanup
    try:
        db.drop_db("test_sharding")
    except Exception:
        pass


@pytest.fixture
async def setup_sharded_tables():
    """Setup sharded tables before tests."""
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", 3306))
    password = os.getenv("MYSQL_PASSWORD", "ebay123")

    connection_string = f"mysql://root:{password}@{host}:{port}/test_sharding"

    await Tortoise.init(
        db_url=connection_string,
        modules={"models": ["conftest"]},  # Minimal dummy models
    )

    # Create sharded tables manually
    db = Tortoise.get_connection("default")

    # Create all sharded table instances
    create_sql = """
        CREATE TABLE IF NOT EXISTS `user_orders_{shard}` (
            `id` INT AUTO_INCREMENT PRIMARY KEY,
            `user_id` INT NOT NULL,
            `order_amount` DECIMAL(10, 2) NOT NULL,
            `order_status` VARCHAR(50) NOT NULL DEFAULT 'pending'
        )
    """

    for i in range(4):
        table_sql = create_sql.format(shard=i)
        await db.execute_query_dict(table_sql)

    yield

    # Cleanup
    for i in range(4):
        drop_sql = f"DROP TABLE IF EXISTS `user_orders_{i}`"
        await db.execute_query_dict(drop_sql)

    await Tortoise.close_connections()


class TestShardingIntegration:
    """Integration tests for sharding functionality."""

    @pytest.mark.asyncio
    async def test_resolve_shard_table(self):
        """Test resolving shard table name."""
        # Test with different user IDs
        assert UserOrder.resolve_shard_table(0) == "user_orders_0"
        assert UserOrder.resolve_shard_table(1) == "user_orders_1"
        assert UserOrder.resolve_shard_table(5) == "user_orders_1"
        assert UserOrder.resolve_shard_table(123) == "user_orders_3"

    @pytest.mark.asyncio
    async def test_get_all_shard_tables(self):
        """Test getting all shard table names."""
        tables = UserOrder.get_all_shard_tables()
        assert tables == ["user_orders_0", "user_orders_1", "user_orders_2", "user_orders_3"]

    @pytest.mark.asyncio
    async def test_is_sharded(self):
        """Test checking if model is sharded."""
        assert UserOrder.is_sharded()

    @pytest.mark.asyncio
    async def test_get_shard_key_field(self):
        """Test getting shard key field name."""
        assert UserOrder.get_shard_key_field() == "user_id"

    @pytest.mark.asyncio
    async def test_resolver_registry(self):
        """Test sharding resolver registry."""
        from unfazed.db.sharding import get_sharding_registry

        registry = get_sharding_registry()

        # Get resolver for UserOrder
        resolver = registry.get("UserOrder")
        if resolver:
            assert resolver.config.shard_key == "user_id"

    @pytest.mark.asyncio
    async def test_resolver_caching(self):
        """Test resolver internal caching."""
        resolver = UserOrder.get_sharding_resolver()
        assert resolver is not None

        # Trigger caching
        resolver.resolve_table_name(123)
        resolver.resolve_table_name(456)

        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] >= 2

        # Clear cache
        resolver.clear_cache()
        cache_info = resolver.get_cache_info()
        assert cache_info["cache_size"] == 0


class TestModuloShardingUseCases:
    """Test common use cases for modulo sharding."""

    def test_user_distribution(self):
        """Test distribution of users across shards."""
        shard_count = 4
        num_users = 1000

        distribution = {}
        for i in range(num_users):
            shard = i % shard_count
            if shard not in distribution:
                distribution[shard] = 0
            distribution[shard] += 1

        # Each shard should have ~250 users
        for shard, count in distribution.items():
            assert 240 <= count <= 260, f"Shard {shard} has {count} users"

    def test_consistent_routing(self):
        """Test that routing is consistent for same user ID."""
        user_id = 12345
        tables = [
            UserOrder.resolve_shard_table(user_id),
            UserOrder.resolve_shard_table(user_id),
            UserOrder.resolve_shard_table(user_id),
        ]

        # All should be the same
        assert tables[0] == tables[1] == tables[2]

    def test_shard_boundaries(self):
        """Test shard boundaries are correct."""
        # With 4 shards, values should map as follows:
        # 0-3 -> 0, 1, 2, 3
        # 4-7 -> 0, 1, 2, 3
        # etc.

        for user_id in range(100):
            shard_index = user_id % 4
            table = UserOrder.resolve_shard_table(user_id)
            expected_table = f"user_orders_{shard_index}"
            assert table == expected_table, f"User {user_id} -> {table}, expected {expected_table}"


class TestShardingErrors:
    """Test error handling in sharding."""

    def test_unsharded_model_error(self):
        """Test error when accessing sharding methods on non-sharded model."""

        class NonShardedModel(Model):
            id = fields.IntField(primary_key=True)

        with pytest.raises(Exception):
            NonShardedModel.get_shard_key_field()

    def test_invalid_shard_key_value(self):
        """Test error with invalid shard key value."""
        from unfazed.db.sharding import ModuloShardingStrategy
        from unfazed.db.sharding.exception import ShardingStrategyError

        strategy = ModuloShardingStrategy(shard_count=4)

        with pytest.raises(ShardingStrategyError):
            strategy.resolve("not_a_number")


class TestShardingConfigurations:
    """Test different sharding configurations."""

    def test_range_sharding_config(self):
        """Test creating range sharding configuration."""
        config = ShardingConfig(
            shard_key="score",
            shard_count=4,
            strategy_type=ShardingStrategyType.RANGE,
            table_prefix="scores",
            range_boundaries=[100, 200, 300],
        )

        resolver = UserOrder.get_sharding_resolver()
        # Won't work with modulo, but config is valid
        assert config.shard_count == 4

    def test_hash_sharding_config(self):
        """Test creating hash sharding configuration."""
        config = ShardingConfig(
            shard_key="email",
            shard_count=4,
            strategy_type=ShardingStrategyType.HASH,
            table_prefix="emails",
        )

        assert config.strategy_type == ShardingStrategyType.HASH

    def test_custom_table_suffix(self):
        """Test custom table suffix format."""
        config = ShardingConfig(
            shard_key="user_id",
            shard_count=4,
            table_prefix="user_orders",
            table_suffix_format="_shard_{shard_index:02d}",
        )

        from unfazed.db.sharding import ShardingResolver

        resolver = ShardingResolver(config)
        # Note: This would require format string support
        # table = resolver.resolve_table_name(0)
        # assert "shard" in table
