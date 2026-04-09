# 分表（Sharding）

Unfazed 已支持基于 Tortoise ORM 的模型级分表能力。

当前支持的策略：

- 取模分表（modulo）
- 范围分表（range）
- 哈希分表（hash）
- 一致性哈希分表（consistent hash）

## 设计目标

- 与现有 Tortoise 模型保持兼容。
- 路由行为清晰、可预测。
- 分片策略可扩展。
- 核心行为可被单测和集成测试验证。

## 核心 API

```python
from unfazed.db.sharding import (
    ShardingConfig,
    ShardingMixin,
    ShardingStrategyType,
)
```

### 1）定义分表模型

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

### 2）解析目标分表

```python
assert UserOrder.resolve_shard_table(123) == "user_orders_3"
assert UserOrder.get_all_shard_tables() == [
    "user_orders_0",
    "user_orders_1",
    "user_orders_2",
    "user_orders_3",
]
```

### 3）获取路由元信息

```python
resolver = UserOrder.get_sharding_resolver()
metadata = resolver.resolve_metadata(123, "UserOrder")

assert metadata.shard_index == 3
assert metadata.target_table == "user_orders_3"
```

### 4）查询执行层自动路由

`ShardingMixin` 现在支持真实 SQL 执行层路由（不只是解析器元信息）：

```python
# SELECT 会自动路由到目标分表
orders = await UserOrder.filter_shard(123, order_status="pending")

# INSERT 会自动路由到目标分表
created = await UserOrder.create_shard(
    user_id=123,
    amount=88.50,
)

# UPDATE/DELETE 也会按分片键路由
created.amount = 100
await created.save_to_shard()
await created.delete_from_shard()
```

### 5）Aerich 集成（init-db / upgrade / downgrade）

现在在 Aerich 的 schema 运维命令执行后，会自动同步分表：

- `aerich init-db`：创建基础表 + 分表
- `aerich upgrade`：执行迁移 + 同步分表
- `aerich downgrade`：回滚迁移 + 同步分表

如果检测到分表模型，命令输出会显示每个模型已同步的分表清单。

## 你的场景：按字段取模分表

针对“按某个字段取模分表”的需求：

```python
ShardingConfig(
    shard_key="your_field",
    shard_count=16,
    strategy_type=ShardingStrategyType.MODULO,
    table_prefix="your_table",
)
```

路由公式：

$$
\text{shard\_index} = \text{int}(\text{your\_field}) \bmod N
$$

数据会路由到 `your_table_0 ... your_table_15`。

## 策略建议

- `MODULO`：数值型 ID 场景下性能最好、最稳定。
- `RANGE`：适合时间段或区间数据。
- `HASH`：适合字符串 key。
- `CONSISTENT_HASH`：适合后续可能扩缩容的场景。

## 自验证测试覆盖

已提供测试：

- 策略单测（`test_sharding_strategy.py`）
- 解析器单测（`test_sharding_resolver.py`）
- 功能行为测试（`test_sharding_functional.py`）
- MySQL 集成测试（`test_sharding_integration.py`）

## 主要实现心路

1. 先把分表能力独立为模块，避免侵入原有 ORM 驱动逻辑。
2. 用策略模式承载分片算法，降低未来扩展成本。
3. 用 Resolver 统一处理 `key -> shard_index -> table_name`。
4. 用 `ShardingMixin` 把使用门槛降到模型层。
5. 通过“算法单测 + 映射单测 + 功能/集成测试”做分层验证。

## 说明

- 当前版本已支持分表模型 API 的执行层路由（SELECT/INSERT/UPDATE/DELETE）。
- 集成测试依赖可访问的 MySQL 实例及兼容的认证配置。
- 不使用分表的模型不会受影响。
