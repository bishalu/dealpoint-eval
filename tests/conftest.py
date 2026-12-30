"""Shared fixtures for the dealpoint offline test suite.

Tests that need the extracted MAUD dataset under `data/raw/` use the
`dataset_available` fixture, which skips cleanly (not an error) when the
dataset is absent, per the M0 spec: the dataset "may be assumed present ...
for the offline suite only if a fixture skips cleanly when it is absent."

Tests cannot reach the network (`_block_network`) unless they are marked
`needs_network` or `needs_model`.
"""

from __future__ import annotations

import os
import socket

import pytest
import requests

from dealpoint.config import CANONICAL_DIR, CONTRACTS_DIR, CSV_PATHS, N_CONTRACTS, SECTIONS_DIR


@pytest.fixture(autouse=True)
def _fast_retry_backoff(monkeypatch):
    """M4.1: `call_with_retries`'s backoff is real exponential backoff based
    at `dealpoint.config.API_RETRY_BASE_DELAY_S` (default ~1.0s) so a real
    retried sweep actually waits between attempts. The offline suite (incl.
    the pre-existing `gate_m1` API-error test) must stay sub-second, so every
    test gets a tiny base delay unless it opts out by monkeypatching this
    back up itself.
    """
    monkeypatch.setattr("dealpoint.agent._common.API_RETRY_BASE_DELAY_S", 0.001)


@pytest.fixture(autouse=True)
def _no_langsmith(monkeypatch):
    """Keep LangSmith tracing off, whatever this shell has set."""
    for name in list(os.environ):
        if name.startswith(("LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Fail any test that looks up or connects to another machine.

    `pytest.fail` raises a BaseException, so code that catches `Exception` and
    falls back, as `fetch_prices` does, cannot hide the attempt. Subprocesses
    are not covered.
    """
    if any(request.node.get_closest_marker(m) for m in ("needs_network", "needs_model")):
        return

    def refuse(host) -> None:
        pytest.fail(
            f"this test tried to reach {host!r}, but tests run without the network. Replace "
            "the call with a stub, or mark the test needs_network if it must be live."
        )

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name and name not in LOCAL_HOSTS:
            refuse(name)
        return real_getaddrinfo(host, *args, **kwargs)

    def check(address) -> None:
        # Unix sockets have a path or bytes for an address, not a (host, port) tuple.
        if isinstance(address, tuple) and address[0] not in LOCAL_HOSTS:
            refuse(address[0])

    def connect(self, address):
        check(address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


@pytest.fixture
def price_list_offline(monkeypatch):
    """Make the live price list unreachable, so `fetch_prices` uses the pinned prices."""

    def unreachable(*args, **kwargs):
        raise requests.ConnectionError("the live price list is unreachable in tests")

    monkeypatch.setattr(requests, "get", unreachable)


@pytest.fixture
def saved_queries(monkeypatch, tmp_path):
    """Made-up queries for version A1, in place of the ones that a model writes."""
    from dealpoint.eval import query_writer

    path = tmp_path / "saved" / "queries.json"
    path.parent.mkdir()
    query_writer.generate(query_writer.FakeWriter(), "fake", path)
    monkeypatch.setattr(query_writer, "MODEL_QUERIES_PATH", path)
    return path


def _dataset_present() -> bool:
    if not CONTRACTS_DIR.is_dir():
        return False
    if len(list(CONTRACTS_DIR.glob("contract_*.txt"))) != N_CONTRACTS:
        return False
    return all(path.exists() for path in CSV_PATHS.values())


@pytest.fixture(scope="session")
def dataset_available() -> bool:
    return _dataset_present()


@pytest.fixture(autouse=False)
def require_dataset(dataset_available: bool) -> None:
    if not dataset_available:
        pytest.skip("MAUD dataset not present under data/raw/ (offline fixture skip)")


@pytest.fixture
def require_derived_data() -> None:
    if not (CANONICAL_DIR.is_dir() and SECTIONS_DIR.is_dir()):
        pytest.skip("agreement texts not built under data/derived/; run `just data`")
