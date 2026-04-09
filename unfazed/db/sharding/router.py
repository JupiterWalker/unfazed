"""Execution-layer table router for Tortoise ORM sharding.

Provides a synchronous context manager that temporarily swaps a model's
``_meta`` attributes (basetable, basequery, db_table) to redirect queries
to the correct physical shard table.

Safety guarantee
----------------
``_MetaRouter`` is a *synchronous* context manager.  Tortoise ORM's
``_make_query()`` (SELECT / UPDATE / DELETE) and ``BaseExecutor.__init__``
(INSERT) are **also fully synchronous** -- they contain no ``await`` points.
Because Python's asyncio event loop only switches tasks at ``await`` points,
no other coroutine can observe the `_meta` mutation while the context manager
is active.  The restore in ``__exit__`` happens before the first ``await`` in
any caller, making concurrent use completely safe without any lock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Type

from pypika_tortoise import Table

if TYPE_CHECKING:
    from tortoise import Model


class _MetaRouter:
    """Synchronous context manager that routes a model to a shard table.

    Usage (inside a synchronous function -- no ``await`` between enter/exit)::

        with _MetaRouter(Order, "orders_3"):
            executor = db.executor_class(model=Order, db=db)
        # _meta fully restored here; use executor freely with awaits
    """

    __slots__ = (
        "model",
        "shard_table",
        "_orig_db_table",
        "_orig_basetable",
        "_orig_basequery",
        "_orig_basequery_all",
    )

    def __init__(self, model: Type["Model"], shard_table: str) -> None:
        self.model = model
        self.shard_table = shard_table

    def __enter__(self) -> "_MetaRouter":
        meta = self.model._meta
        # Save originals
        self._orig_db_table = meta.db_table
        self._orig_basetable = meta.basetable
        self._orig_basequery = meta.basequery
        self._orig_basequery_all = meta.basequery_all_fields

        # Swap to shard table (all synchronous -- no await hazard)
        new_table = Table(name=self.shard_table, schema=meta.schema)
        meta.db_table = self.shard_table
        meta.basetable = new_table
        meta.basequery = meta.db.query_class.from_(new_table)
        meta.basequery_all_fields = meta.basequery.select(*meta.db_fields)
        return self

    def __exit__(self, *args: Any) -> None:
        meta = self.model._meta
        meta.db_table = self._orig_db_table
        meta.basetable = self._orig_basetable
        meta.basequery = self._orig_basequery
        meta.basequery_all_fields = self._orig_basequery_all
