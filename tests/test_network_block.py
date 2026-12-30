"""The suite's own network block (`_block_network` in conftest.py)."""

from __future__ import annotations

import asyncio
import socket

import pytest
import requests

from dealpoint.eval.spend import fetch_prices

EXPLANATION = "tests run without the network"


def test_a_connection_to_another_machine_fails_and_says_why():
    # 192.0.2.1 is reserved for documentation, so nothing answers there.
    with pytest.raises(pytest.fail.Exception, match=EXPLANATION):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with socket.socket() as sock, pytest.raises(pytest.fail.Exception, match=EXPLANATION):
        sock.connect_ex(("192.0.2.1", 443))
    with pytest.raises(pytest.fail.Exception, match="example.com"):
        requests.get("https://example.com", timeout=1)


def test_code_that_swallows_errors_cannot_hide_a_connection():
    with pytest.raises(pytest.fail.Exception, match="openrouter.ai"):
        fetch_prices()


def test_local_sockets_still_work():
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(server.getsockname(), timeout=1).close()
    asyncio.run(asyncio.sleep(0))
