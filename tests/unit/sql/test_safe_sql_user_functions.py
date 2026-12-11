"""Restricted mode can be told to accept the operator's own read-only functions.

The function allowlist is fixed, so a database's own functions are refused. With
``--restricted-allow-functions`` the operator names patterns for functions that may be called.
A matching name is accepted only if the catalog says every function of that name is a STABLE
or IMMUTABLE sql/plpgsql function outside the system schemas. The read-only transaction stays
in place as the second barrier.
"""

from unittest.mock import AsyncMock
from unittest.mock import Mock

import pytest

from postgres_mcp.sql import SafeSqlDriver
from postgres_mcp.sql import SqlDriver
from postgres_mcp.sql.safe_sql import parse_allowed_function_patterns

PROBE_MARKER = "AS is_read_only"
CALL = "SELECT count(*) FROM fn_report_get_by_business(1, NULL::integer[], false)"


def _driver(catalog: dict[str, bool] | None, probe_error: Exception | None = None):
    """A base driver whose catalog probe answers from ``catalog`` (name -> read-only verdict)."""

    async def execute_query(query, params=None, force_readonly=False):
        if PROBE_MARKER not in query:
            return []
        if probe_error:
            raise probe_error
        if catalog is None:
            return None
        names = (params or [[]])[0]
        return [SqlDriver.RowResult(cells={"proname": name, "is_read_only": catalog[name]}) for name in names if name in catalog]

    driver = Mock(spec=SqlDriver)
    driver.execute_query = AsyncMock(side_effect=execute_query)
    return driver


def _executed(driver) -> list[str]:
    return [c.args[0] for c in driver.execute_query.await_args_list if PROBE_MARKER not in c.args[0]]


@pytest.mark.asyncio
async def test_user_function_rejected_by_default():
    driver = _driver({"fn_report_get_by_business": True})
    safe_driver = SafeSqlDriver(sql_driver=driver)

    with pytest.raises(ValueError, match="Error validating query"):
        await safe_driver.execute_query(CALL)

    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        CALL,
        "SELECT fn_report_total(1)",
        "SELECT public.fn_report_total(1)",
        "EXPLAIN (ANALYZE, BUFFERS) " + CALL,
        "SELECT id FROM users WHERE fn_report_total(id) > 0",
    ],
)
async def test_matching_read_only_function_runs(query):
    driver = _driver({"fn_report_get_by_business": True, "fn_report_total": True})
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    await safe_driver.execute_query(query)

    assert _executed(driver) == ["/* crystaldba */ " + query]
    assert all(c.kwargs["force_readonly"] is True for c in driver.execute_query.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "catalog",
    [
        {"fn_report_get_by_business": False},
        {},
        None,
    ],
    ids=["not-read-only", "unknown-function", "no-catalog-answer"],
)
async def test_matching_function_the_catalog_does_not_clear_is_rejected(catalog):
    driver = _driver(catalog)
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    with pytest.raises(ValueError, match="fn_report_get_by_business"):
        await safe_driver.execute_query(CALL)

    assert _executed(driver) == []


@pytest.mark.asyncio
async def test_catalog_failure_rejects_the_query():
    driver = _driver({}, probe_error=RuntimeError("connection lost"))
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    with pytest.raises(ValueError, match="Could not check functions against the catalog"):
        await safe_driver.execute_query(CALL)

    assert _executed(driver) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "SELECT pg_terminate_backend(1)",
        "SELECT other_function(1)",
        "SELECT FN_report_total(1) FROM users WHERE pg_sleep(1) IS NULL",
    ],
)
async def test_function_outside_the_patterns_is_rejected_without_a_lookup(query):
    driver = _driver({"pg_terminate_backend": True, "other_function": True, "pg_sleep": True})
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    with pytest.raises(ValueError, match="Error validating query"):
        await safe_driver.execute_query(query)

    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_one_uncleared_function_rejects_the_whole_query():
    driver = _driver({"fn_report_total": True, "fn_report_refresh": False})
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    with pytest.raises(ValueError, match="fn_report_refresh"):
        await safe_driver.execute_query("SELECT fn_report_total(1), fn_report_refresh(1)")

    assert _executed(driver) == []


@pytest.mark.asyncio
async def test_patterns_do_not_allow_writes():
    driver = _driver({"fn_report_total": True})
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    with pytest.raises(ValueError, match="Error validating query"):
        await safe_driver.execute_query("EXPLAIN ANALYZE DELETE FROM users WHERE fn_report_total(id) > 0")

    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_catalog_probe_requires_every_overload_to_be_read_only():
    driver = _driver({"fn_report_total": True})
    safe_driver = SafeSqlDriver(sql_driver=driver, allowed_function_patterns=["fn_*"])

    await safe_driver.execute_query("SELECT fn_report_total(1)")

    probe = next(c.args[0] for c in driver.execute_query.await_args_list if PROBE_MARKER in c.args[0])
    for condition in ("bool_and", "provolatile", "prokind", "prosecdef", "lanname", "nspname"):
        assert condition in probe


def test_parse_patterns():
    assert parse_allowed_function_patterns("fn_*, report_get_by_id ,fn_doc?") == ["fn_*", "report_get_by_id", "fn_doc?"]


@pytest.mark.parametrize("value", ["*", "?fn", "", "fn_*,", "fn_*;drop", "pg_catalog.fn_*", "fn *", "fn_[a-z]"])
def test_parse_patterns_rejects_unsafe_values(value):
    with pytest.raises(ValueError, match="function pattern"):
        parse_allowed_function_patterns(value)


async def _create_functions(sql_driver):
    pool = await sql_driver.connect().pool_connect()
    async with pool.connection() as conn:
        await conn.execute("DROP TABLE IF EXISTS user_function_notes CASCADE")
        await conn.execute("CREATE TABLE user_function_notes (id SERIAL PRIMARY KEY, body TEXT NOT NULL)")
        await conn.execute("INSERT INTO user_function_notes (body) VALUES ('first'), ('second')")
        await conn.execute(
            "CREATE OR REPLACE FUNCTION fn_notes_list() RETURNS SETOF user_function_notes LANGUAGE sql STABLE AS 'SELECT * FROM user_function_notes'"
        )
        await conn.execute(
            """
            CREATE OR REPLACE FUNCTION fn_notes_add() RETURNS integer LANGUAGE plpgsql VOLATILE AS $$
            BEGIN
                INSERT INTO user_function_notes (body) VALUES ('added');
                RETURN 1;
            END $$
            """
        )
        await conn.execute(
            """
            CREATE OR REPLACE FUNCTION fn_notes_mislabeled() RETURNS integer LANGUAGE plpgsql STABLE AS $$
            BEGIN
                RETURN fn_notes_add();
            END $$
            """
        )


async def _drop_functions(sql_driver):
    pool = await sql_driver.connect().pool_connect()
    try:
        async with pool.connection() as conn:
            await conn.execute("DROP FUNCTION IF EXISTS fn_notes_mislabeled()")
            await conn.execute("DROP FUNCTION IF EXISTS fn_notes_add()")
            await conn.execute("DROP FUNCTION IF EXISTS fn_notes_list()")
            await conn.execute("DROP TABLE IF EXISTS user_function_notes CASCADE")
    finally:
        await pool.close()


async def _note_count(sql_driver) -> int:
    rows = await sql_driver.execute_query("SELECT count(*) AS total FROM user_function_notes")
    assert rows is not None
    return rows[0].cells["total"]


@pytest.mark.asyncio
async def test_user_functions_with_real_db(test_postgres_connection_string):
    """The catalog clears a STABLE function, refuses a VOLATILE one, and a mislabeled one cannot write."""
    connection_string, _ = test_postgres_connection_string
    base_driver = SqlDriver(engine_url=connection_string)
    await _create_functions(base_driver)
    try:
        safe_driver = SafeSqlDriver(sql_driver=base_driver, timeout=30, allowed_function_patterns=["fn_notes_*"])

        rows = await safe_driver.execute_query("SELECT count(*) AS total FROM fn_notes_list()")
        assert rows is not None and rows[0].cells["total"] == 2

        plan = await safe_driver.execute_query("EXPLAIN (ANALYZE, FORMAT JSON) SELECT count(*) FROM fn_notes_list()")
        assert plan is not None and "Execution Time" in plan[0].cells["QUERY PLAN"][0]

        with pytest.raises(ValueError, match="fn_notes_add is not allowed"):
            await safe_driver.execute_query("SELECT fn_notes_add()")

        with pytest.raises(Exception, match="read-only transaction"):
            await safe_driver.execute_query("SELECT fn_notes_mislabeled()")

        assert await _note_count(base_driver) == 2
    finally:
        await _drop_functions(base_driver)
