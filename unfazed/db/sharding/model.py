"""Sharding model mixin and QuerySet with full execution-layer routing.

How routing works
-----------------
Tortoise ORM builds SQL in *synchronous* ``_make_query()`` methods that use
``model._meta.basetable`` / ``model._meta.basequery_all_fields``.  For
INSERT, ``BaseExecutor.__init__`` (also synchronous) uses the same attributes
plus ``model._meta.db_table`` as the EXECUTOR_CACHE key.

Because these paths are synchronous (no ``await``), we can safely swap
``_meta`` attributes in a ``with _MetaRouter(...)`` block, call the tortoise
internals, and restore immediately -- all *before* the first ``await``.  Any
subsequent ``await`` operates on SQL strings that already encode the correct
shard table; the class-level ``_meta`` is already restored and safe for
concurrent coroutines.

Public API
----------
Model-level (classmethods):
    - ``filter_shard(shard_key_value, **kwargs)``  -> returns a QuerySet
    - ``get_shard(shard_key_value, **kwargs)``      -> single object or raises
    - ``get_or_none_shard(shard_key_value, **kwargs)``
    - ``create_shard(**kwargs)``                   -> creates + inserts
    - ``from_all_shards(**filter_kwargs)``          -> scatter-gather list

Instance-level (on a model instance):
    - ``await instance.save_to_shard(...)``
    - ``await instance.delete_from_shard(...)``
"""

from __future__ import annotations

import typing as t
from typing import Any, Dict, List, Optional, Type, cast

from tortoise import Model
from tortoise.exceptions import IntegrityError, OperationalError
from tortoise.queryset import QuerySet

from .config import ShardingConfig
from .exception import ShardingConfigError, ShardingKeyError
from .resolver import ShardingResolver, ShardingResolverRegistry
from .router import _MetaRouter

# ---------------------------------------------------------------------------
# Global resolver registry
# ---------------------------------------------------------------------------

_sharding_registry = ShardingResolverRegistry()


def get_sharding_registry() -> ShardingResolverRegistry:
    """Return the process-wide ShardingResolverRegistry instance."""
    return _sharding_registry


# ---------------------------------------------------------------------------
# ShardingQuerySet -- execution-layer routing for SELECT / UPDATE / DELETE
# ---------------------------------------------------------------------------


class ShardingQuerySet(QuerySet):
    """QuerySet subclass that routes all queries to a specific shard table.

    The shard table swap happens entirely inside the synchronous
    ``_make_query()`` call so it is invisible to the asyncio event loop.
    """

    __slots__ = ("_shard_table",)

    def __init__(self, model: Type[Model], shard_table: str) -> None:
        super().__init__(model)
        self._shard_table: str = shard_table

    # ------------------------------------------------------------------
    # Core routing hook
    # ------------------------------------------------------------------

    def _make_query(self) -> None:
        """Build the SQL query using the shard table instead of the default."""
        with _MetaRouter(self.model, self._shard_table):
            super()._make_query()
        # self.query now holds the correct SQL; _meta is fully restored.

    # ------------------------------------------------------------------
    # Clone support -- preserve _shard_table through chained calls
    # ------------------------------------------------------------------

    def _clone(self) -> "ShardingQuerySet":
        clone = super()._clone()
        clone._shard_table = self._shard_table
        return clone

    def __repr__(self) -> str:
        return f"<ShardingQuerySet shard_table={self._shard_table!r}>"


# ---------------------------------------------------------------------------
# ShardingMixin -- adds sharding API to any Tortoise Model subclass
# ---------------------------------------------------------------------------


class ShardingMixin:
    """Mix into a Tortoise ``Model`` to enable horizontal sharding.

    Example::

        class Order(Model, ShardingMixin):
            _sharding_config = ShardingConfig(
                shard_key="user_id",
                shard_count=4,
                table_prefix="orders",
            )
            id = fields.IntField(primary_key=True)
            user_id = fields.IntField()
            amount = fields.DecimalField(max_digits=10, decimal_places=2)

            class Meta:
                table = "orders_0"   # canonical / prototype table

        # Query shard for user_id=123  ->  reads from orders_3
        orders = await Order.filter_shard(123, amount__gte=50)

        # Create to correct shard automatically
        order = await Order.create_shard(user_id=123, amount=99.0)

        # Save an instance to its shard
        order.amount = 150.0
        await order.save_to_shard()
    """

    _sharding_config: Optional[ShardingConfig] = None
    _sharding_resolver: Optional[ShardingResolver] = None

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    @classmethod
    def get_sharding_config(cls) -> Optional[ShardingConfig]:
        """Return the :class:`ShardingConfig` for this model, or ``None``."""
        return cls._sharding_config

    @classmethod
    def is_sharded(cls) -> bool:
        """Return ``True`` if sharding is configured for this model."""
        return cls._sharding_config is not None

    @classmethod
    def get_sharding_resolver(cls) -> ShardingResolver:
        """Return the (lazily created) :class:`ShardingResolver` instance.

        Raises:
            ShardingConfigError: if the model has no ``_sharding_config``.
        """
        if not cls.is_sharded() or not cls._sharding_config:
            raise ShardingConfigError(f"Model {cls.__name__} has no sharding config")
        if cls._sharding_resolver is None:
            cls._sharding_resolver = ShardingResolver(cls._sharding_config)
            _sharding_registry.register(cls.__name__, cls._sharding_resolver)
        return cls._sharding_resolver

    @classmethod
    def resolve_shard_table(cls, shard_key_value: Any) -> str:
        """Resolve the physical table name for *shard_key_value*."""
        return cls.get_sharding_resolver().resolve_table_name(shard_key_value)

    @classmethod
    def get_all_shard_tables(cls) -> List[str]:
        """Return the list of ALL physical shard table names."""
        return cls.get_sharding_resolver().get_all_table_names()

    @classmethod
    def get_shard_key_field(cls) -> str:
        """Return the model field name used as the shard key."""
        if not cls.is_sharded() or not cls._sharding_config:
            raise ShardingKeyError(f"Model {cls.__name__} is not sharded")
        return cls._sharding_config.shard_key

    # ------------------------------------------------------------------
    # QuerySet-based API (classmethods)
    # ------------------------------------------------------------------

    @classmethod
    def filter_shard(cls, shard_key_value: Any, **kwargs: Any) -> ShardingQuerySet:
        """Return a :class:`ShardingQuerySet` routed to the correct shard.

        Additional keyword arguments are forwarded to ``.filter()``.

        Example::

            qs = Order.filter_shard(123, status="completed")
            rows = await qs
        """
        shard_table = cls.resolve_shard_table(shard_key_value)
        qs = ShardingQuerySet(cls, shard_table)
        if kwargs:
            qs = qs.filter(**kwargs)
        return qs

    @classmethod
    async def get_shard(cls, shard_key_value: Any, **kwargs: Any) -> Any:
        """Fetch a single object from the correct shard.

        Raises:
            DoesNotExist: if no matching record.
            MultipleObjectsReturned: if more than one.
        """
        return await cls.filter_shard(shard_key_value, **kwargs).get()

    @classmethod
    async def get_or_none_shard(cls, shard_key_value: Any, **kwargs: Any) -> Optional[Any]:
        """Fetch a single object from the correct shard, or ``None``."""
        return await cls.filter_shard(shard_key_value, **kwargs).get_or_none()

    @classmethod
    async def create_shard(cls, **kwargs: Any) -> Any:
        """Create and INSERT a new instance into the correct shard table.

        The shard key field must be present in *kwargs*.

        Raises:
            ShardingKeyError: if the shard key field is missing or None.
        """
        instance = cls(**kwargs)
        await instance.save_to_shard()
        return instance

    @classmethod
    async def from_all_shards(cls, **filter_kwargs: Any) -> List[Any]:
        """Execute a query across ALL shard tables and merge the results.

        Queries run sequentially to avoid exhausting the connection pool.

        Example::

            all_orders = await Order.from_all_shards(status="pending")
        """
        tables = cls.get_all_shard_tables()
        results: List[Any] = []
        for table in tables:
            qs = ShardingQuerySet(cls, table)
            if filter_kwargs:
                qs = qs.filter(**filter_kwargs)
            results.extend(await qs)
        return results

    # ------------------------------------------------------------------
    # Instance-level save / delete
    # ------------------------------------------------------------------

    async def save_to_shard(
        self,
        using_db: Any = None,
        update_fields: Optional[t.Iterable[str]] = None,
        force_create: bool = False,
        force_update: bool = False,
    ) -> None:
        """Save this instance to the shard table determined by the shard key.

        Drop-in replacement for ``Model.save()`` with automatic shard routing.

        The ``_meta`` swap + ``BaseExecutor`` construction are *synchronous*
        and complete before the first ``await``, guaranteeing async safety.
        """
        model_cls = cast(Type[Model], self.__class__)

        if not self.__class__.is_sharded():
            return await Model.save(
                cast(Model, self),
                using_db=using_db,
                update_fields=update_fields,
                force_create=force_create,
                force_update=force_update,
            )

        config = self.__class__.get_sharding_config()
        if not config:
            raise ShardingConfigError(f"Model {model_cls.__name__} has no sharding config")

        shard_key: str = config.shard_key
        shard_value: Any = getattr(self, shard_key, None)
        if shard_value is None:
            raise ShardingKeyError(
                f"Shard key field '{shard_key}' is None on {model_cls.__name__}; "
                "cannot determine target shard table."
            )

        shard_table = self.__class__.resolve_shard_table(shard_value)
        model_instance = cast(Model, self)
        db = using_db or model_instance._choose_db(True)

        # ------------------------------------------------------------------
        # SYNCHRONOUS critical section:
        #   swap _meta -> build executor (populates EXECUTOR_CACHE) -> restore
        # No await between __enter__ and __exit__.
        # ------------------------------------------------------------------
        with _MetaRouter(model_cls, shard_table):
            executor = db.executor_class(model=model_cls, db=db)
        # _meta restored; executor already embeds the shard-specific SQL.

        # ------------------------------------------------------------------
        # ASYNC section: use the pre-configured executor safely.
        # ------------------------------------------------------------------
        await model_instance._pre_save(db, update_fields)

        created: bool
        if force_create:
            await executor.execute_insert(self)
            created = True
        elif force_update:
            rows = await executor.execute_update(model_instance, update_fields)
            if rows == 0:
                raise IntegrityError(
                    f"Can't update object that doesn't exist. PK: {model_instance.pk}"
                )
            created = False
        else:
            if model_instance._saved_in_db or update_fields:
                if model_instance.pk is None:
                    await executor.execute_insert(model_instance)
                    created = True
                else:
                    await executor.execute_update(model_instance, update_fields)
                    created = False
            else:
                await executor.execute_insert(model_instance)
                created = True

        model_instance._saved_in_db = True
        await model_instance._post_save(db, created, update_fields)

    async def delete_from_shard(self, using_db: Any = None) -> None:
        """Delete this instance from its shard table.

        Drop-in replacement for ``Model.delete()`` with shard routing.
        """
        model_cls = cast(Type[Model], self.__class__)
        model_instance = cast(Model, self)

        if not self.__class__.is_sharded():
            return await Model.delete(model_instance, using_db=using_db)

        config = self.__class__.get_sharding_config()
        if not config:
            raise ShardingConfigError(f"Model {model_cls.__name__} has no sharding config")

        shard_key: str = config.shard_key
        shard_value: Any = getattr(self, shard_key, None)
        if shard_value is None:
            raise ShardingKeyError(
                f"Shard key field '{shard_key}' is None on {model_cls.__name__}; "
                "cannot determine target shard table."
            )

        if not model_instance._saved_in_db:
            raise OperationalError("Can't delete unpersisted record")

        shard_table = self.__class__.resolve_shard_table(shard_value)
        db = using_db or model_instance._choose_db(True)

        # Synchronous: swap _meta -> create executor -> restore
        with _MetaRouter(model_cls, shard_table):
            executor = db.executor_class(model=model_cls, db=db)

        await model_instance._pre_delete(db)
        await executor.execute_delete(model_instance)
        await model_instance._post_delete(db)


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------


def create_sharded_model(
    model_name: str,
    fields_dict: Dict[str, Any],
    sharding_config: ShardingConfig,
    base_classes: tuple = (Model, ShardingMixin),
) -> Type[Model]:
    """Dynamically create a sharded model class.

    Args:
        model_name: Class name for the new model.
        fields_dict: Tortoise field definitions (``{name: FieldInstance}``).
        sharding_config: Sharding configuration.
        base_classes: Must include ``Model`` and ``ShardingMixin``.

    Returns:
        A new model class with sharding configured.
    """
    model_cls = type(model_name, base_classes, fields_dict)
    model_cls._sharding_config = sharding_config
    return model_cls
