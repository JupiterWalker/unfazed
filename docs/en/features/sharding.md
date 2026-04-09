# Sharding

Unfazed now supports model-level table sharding with Tortoise ORM.

This feature focuses on horizontal table partitioning and supports:

- modulo sharding: `shard_index = key % shard_count`
- range sharding
- hash sharding
- consistent hash sharding

## Design Goals

- Keep compatibility with existing Tortoise models.
- Make shard routing explicit and predictable.
- Keep strategy logic replaceable with clear abstractions.
- Provide testable behavior for resolver and strategy layers.

## Core API

Use the new module:

```python
from unfazed.db.sharding import (
    ShardingConfig,
    ShardingMixin,
    ShardingStrategyType,
)
```

### 1) Define a sharded model

```python
from tortoise import Model, fields
from unfazed.db.sharding import ShardingConfig, ShardingMixin, ShardingStrategyType

class UserOrder(Model, ShardingMixin):
    _sharding_config = ShardingConfig(
        shard_key="user_id",
        shard_count=4,
        strategy_type=ShardingStrategyType.MODULO,
        table_prefix="user_orders",
    )

    id = fields.IntField(primary_key=True)
    user_id = fields.IntField()
    amount = fields.DecimalField(max_digits=10, decimal_places=2)

    class Meta:
        table = "user_orders_0"
```

### 2) Resolve target table

```python
assert UserOrder.resolve_shard_table(123) == "user_orders_3"
assert UserOrder.get_all_shard_tables() == [
    "user_orders_0",
    "user_orders_1",
    "user_orders_2",
    "user_orders_3",
]
```

### 3) Inspect resolver metadata

```python
resolver = UserOrder.get_sharding_resolver()
metadata = resolver.resolve_metadata(123, "UserOrder")

assert metadata.shard_index == 3
assert metadata.target_table == "user_orders_3"
```

### 4) Execution-layer auto-routing

`ShardingMixin` now supports real SQL execution routing (not only resolver metadata):

```python
# SELECT routes to the resolved shard table
orders = await UserOrder.filter_shard(123, order_status="pending")

# INSERT routes to the resolved shard table
created = await UserOrder.create_shard(
    user_id=123,
    amount=88.50,
)

# UPDATE/DELETE also route by shard key on the instance
created.amount = 100
await created.save_to_shard()
await created.delete_from_shard()
```

### 5) Aerich integration (init-db / upgrade / downgrade)

After Aerich schema operations, Unfazed now syncs physical shard tables automatically.

- `aerich init-db`: create base tables + shard tables
- `aerich upgrade`: apply migration + sync shard tables
- `aerich downgrade`: rollback migration + sync shard tables

If sharded models are detected, command output will include synced table list per model.

## Your Use Case: Modulo by Field

For the requirement "partition by `field % N`":

```python
ShardingConfig(
    shard_key="your_field",
    shard_count=16,
    strategy_type=ShardingStrategyType.MODULO,
    table_prefix="your_table",
)
```

Routing formula:

$$
\text{shard\_index} = \text{int}(\text{your\_field}) \bmod N
$$

Then data goes to `your_table_0 ... your_table_15`.

## Strategy Summary

- `MODULO`: fastest and deterministic for numeric IDs.
- `RANGE`: good for chronological/ranged data.
- `HASH`: suitable for string keys.
- `CONSISTENT_HASH`: better when shard topology may change.

## Self-Validation Coverage

Implemented tests include:

- strategy unit tests (`test_sharding_strategy.py`)
- resolver unit tests (`test_sharding_resolver.py`)
- functional behavior tests (`test_sharding_functional.py`)
- integration tests against MySQL (`test_sharding_integration.py`)

## Main Design Thought Process

1. Isolate sharding into a dedicated module to avoid intrusive ORM-driver coupling.
2. Use strategy pattern to support future extension without changing model API.
3. Add resolver as a single source of truth for `key -> shard_index -> table_name`.
4. Keep model usage simple with `ShardingMixin` helper methods.
5. Validate behavior from three angles: pure strategy math, resolver mapping, integration flow.

## Notes

- Current implementation includes execution-layer routing for SELECT/INSERT/UPDATE/DELETE through sharding model APIs.
- Integration tests require a reachable MySQL instance and compatible auth setup.
- Existing non-sharded models are unaffected.
