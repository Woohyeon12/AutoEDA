"""Python-level DNS/socket guard. Native extensions and browser traffic need separate checks."""

import json
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    attempts = []

    def block(*args: Any, **kwargs: Any) -> NoReturn:
        attempts.append((args, kwargs))
        raise AssertionError("Network access during offline analysis")

    monkeypatch.setenv("AUTOEDA_HOME", str(tmp_path))
    for name in (
        "getaddrinfo",
        "getnameinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "create_connection",
    ):
        monkeypatch.setattr(socket, name, block)
    # Windows asyncio creates a loopback socket pair for its event loop.
    connect = socket.socket.connect

    def local_connect(sock: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(sock, address)
        block(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_connect)
    for name in ("connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, block)
    yield
    assert not attempts, "A network call was caught and suppressed"


def test_local_csv_demo_and_sql() -> None:
    from autoeda.database.query import run_query
    from autoeda.loaders import read_csv
    from autoeda.services.demo import examples
    from autoeda.services.pipeline import run
    from autoeda.settings import configure

    config = configure()
    sources = examples(config)
    sources["extra"] = read_csv(
        b"amount,web\n3,https://example.org/a\n8,https://example.org/b\n", config
    )
    tables = run(sources, config)
    assert tables["extra"].results["amount"].metrics["mean"] == 5.5
    assert tables["extra"].types["web"] == "url"
    result = run_query(
        {name: t.clean for name, t in tables.items()},
        "SELECT SUM(o.quantity) AS units FROM orders o LEFT JOIN products p ON o.product_id = p.product_id",
    )
    assert result.frame.item() == tables["orders"].clean["quantity"].sum()


@pytest.mark.parametrize("page", ["relationships", "statistics", "outliers"])
def test_local_streamlit(page: str) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        f"""
from autoeda.settings import configure
from autoeda.services.demo import examples
from autoeda.services.pipeline import run
from autoeda.ui.stat_pages import render

config=configure()
table=run({{"orders":examples(config)["orders"]}},config)["orders"]
render({page!r},table.raw,table.clean,table.types)
""",
        default_timeout=40,
    ).run()
    assert not app.exception
    result = app.session_state["stat_result"]
    assert result["method"]
    json.dumps(result, allow_nan=False)


def test_offline_dashboard() -> None:
    from streamlit.testing.v1 import AppTest

    from autoeda.settings import ROOT

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    assert app.sidebar.radio
    if app.session_state["meta"]:
        assert "monthly" in app.session_state["tables"]
        assert app.metric
