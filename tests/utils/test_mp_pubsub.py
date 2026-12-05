from __future__ import annotations

import time

import msgpack
import pytest
from freetoken.utils import ZmqPubQueue, ZmqSubQueue


def encode(obj: dict) -> dict:
    return obj


def decode(raw: dict) -> dict:
    return raw


def _close(*queues) -> None:
    for q in queues:
        try:
            q.stop()
        except Exception:
            pass


def test_pub_wait_for_subscribers_then_deliver(tmp_path):
    addr = f"ipc://{tmp_path}/deliver"
    pub = sub = None
    try:
        pub = ZmqPubQueue(
            addr,
            create=True,
            encoder=encode,
            subscribers=["rank 1"],
            subscribe_timeout=10.0,
        )
        sub = ZmqSubQueue(addr, create=False, decoder=decode, name="rank 1")
        pub.wait_for_subscribers()
        msg = {"role": "broadcast", "seq": 1}
        pub.put(msg)
        deadline = time.monotonic() + 2.0
        while sub.empty() and time.monotonic() < deadline:
            pass
        assert sub.empty() is False
        assert sub.get() == msg
    finally:
        _close(sub, pub)


def test_pub_wait_zero_returns_immediately(tmp_path):
    addr = f"ipc://{tmp_path}/zero"
    pub = None
    try:
        pub = ZmqPubQueue(addr, create=True, encoder=encode, subscribers=())
        pub.wait_for_subscribers()
    finally:
        _close(pub)


def test_pub_wait_timeout_without_subscribers(tmp_path):
    addr = f"ipc://{tmp_path}/timeout"
    pub = None
    try:
        pub = ZmqPubQueue(
            addr,
            create=True,
            encoder=encode,
            subscribers=["rank 1"],
            subscribe_timeout=0.5,
        )
        with pytest.raises(RuntimeError, match="rank 1 never subscribed"):
            pub.wait_for_subscribers()
    finally:
        _close(pub)


def test_payload_roundtrip_bytes_identical(tmp_path):
    """XPUB must deliver the same msgpack bytes a PUB would."""
    addr = f"ipc://{tmp_path}/roundtrip"
    pub = sub = None
    try:
        pub = ZmqPubQueue(
            addr,
            create=True,
            encoder=encode,
            subscribers=["rank 1"],
            subscribe_timeout=10.0,
        )
        sub = ZmqSubQueue(addr, create=False, decoder=decode, name="rank 1")
        pub.wait_for_subscribers()
        obj = {"tokens": [1, 2, 3], "nested": {"a": b"\x00\x01"}}
        packed = msgpack.packb(obj, use_bin_type=True)
        pub.put_raw(packed)
        assert sub.get() == obj
    finally:
        _close(sub, pub)
