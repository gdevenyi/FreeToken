from __future__ import annotations

import json
import types

import torch
from freetoken.env import ENV
from freetoken.tokenizer.tokenize import (
    PrefixCache,
    SegmentPrefixCache,
    TokenizeManager,
)
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast


def _make_fast_chat_tokenizer(*, normalized: bool = False) -> PreTrainedTokenizerFast:
    def _tok(tid: int, content: str) -> dict:
        return {
            "id": tid,
            "content": content,
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": normalized,
        }

    raw = {
        "version": "1.0",
        "added_tokens": [
            _tok(11, "<|im_end|>"),
            _tok(12, "<|im_start|>"),
        ],
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {
            "type": "BPE",
            "ignore_merges": False,
            "vocab": {
                "a": 0,
                "b": 1,
                "ab": 2,
                "c": 3,
                "d": 4,
                "x": 5,
                "y": 6,
                "é": 7,
                "中": 8,
                "user": 9,
                "assistant": 10,
            },
            "merges": [["a", "b"]],
        },
    }
    backend = Tokenizer.from_str(json.dumps(raw))
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_prefix_cache_bit_exact_multiturn_and_unicode(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    assert cache.active
    assert len(cache.safe_barriers) == 2

    sys_part = "ab c d " * 25 + "<|im_end|><|im_start|>user é中 ab "
    t1 = f"{sys_part}x y<|im_end|><|im_start|>assistant a b"
    t2 = f"{t1}<|im_end|><|im_start|>user c d é中 ab"
    t3 = f"{sys_part}x y<|im_end|><|im_start|>user d c ab"

    for turn in (t1, t1, t2, t3):
        cached = cache.encode(turn)
        assert cached is not None
        ref = tok.backend_tokenizer.encode(turn, add_special_tokens=False).ids
        assert cached.tolist() == ref

    assert cache.misses == 1
    assert cache.exact_hits == 1
    assert cache.prefix_hits == 2


def test_prefix_cache_env_toggle_off(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "0")
    assert ENV.TOKENIZE_PREFIX_CACHE.current() is False
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    text = "ab c d " * 20 + "<|im_end|><|im_start|>user a b"
    assert cache.encode(text) is None


def test_prefix_cache_skips_normalized_barriers():
    tok = _make_fast_chat_tokenizer(normalized=True)
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    assert not cache.active
    assert cache.encode("ab c d " * 20 + "<|im_end|>a b") is None


def test_prefix_cache_inplace_slot_replacement(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32, max_entries=2)
    base = "ab c d " * 30 + "<|im_end|><|im_start|>user "
    t1 = base + "x y<|im_end|><|im_start|>assistant a b"
    t2 = t1 + "<|im_end|><|im_start|>user c d"
    t3 = t2 + "<|im_end|><|im_start|>assistant x y"
    for p in (t1, t2, t3):
        ids = cache.encode(p)
        assert ids is not None
        assert (
            ids.tolist()
            == tok.backend_tokenizer.encode(p, add_special_tokens=False).ids
        )
    # Same conversation updates in place instead of filling all LRU slots.
    assert len(cache._entries) == 1


def test_segment_prefix_cache_bit_exact(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    calls: list[tuple[str, bool]] = []

    class _DummySeg:
        def __init__(self, text: str, allow_special: bool):
            self.text = text
            self.allow_special = allow_special

    class _DummyQwen4Enc:
        def encode_segment(self, text: str, *, allow_special: bool) -> list[int]:
            calls.append((text, allow_special))
            base = 1000 if allow_special else 0
            return [base + ord(ch) for ch in text]

        def to_tokens(self, segments):
            out = []
            for s in segments:
                if s.text:
                    out.extend(
                        self.encode_segment(s.text, allow_special=s.allow_special)
                    )
            return torch.tensor(out, dtype=torch.int32)

    enc = _DummyQwen4Enc()
    cache = SegmentPrefixCache(min_cache_chars=16)
    s1 = [_DummySeg("<|im_start|>system\n", True), _DummySeg("hello world " * 5, False)]
    s2 = [*s1, _DummySeg("<|im_end|>\n", True), _DummySeg("next turn", False)]

    r1 = cache.encode_segments(enc, s1)
    assert len(calls) == 2
    r2 = cache.encode_segments(enc, s2)
    # Only the 2 new segments were encoded on turn 2.
    assert len(calls) == 4
    assert cache.prefix_hits == 1
    # Exact match re-encodes 0 segments.
    r2_exact = cache.encode_segments(enc, s2)
    assert len(calls) == 4
    assert cache.exact_hits == 1

    # Bit-identical to uncached full encode.
    assert torch.equal(r1, enc.to_tokens(s1))
    assert torch.equal(r2, enc.to_tokens(s2))
    assert torch.equal(r2_exact, r2)


def test_tokenize_manager_uses_prefix_cache_toggle(monkeypatch):
    tok = _make_fast_chat_tokenizer()
    mgr = TokenizeManager(tok)
    mgr._prefix_cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)

    from freetoken.core import SamplingParams
    from freetoken.message import TokenizeMsg

    base = "ab c d " * 25 + "<|im_end|><|im_start|>user "
    p1 = base + "x y<|im_end|><|im_start|>assistant a b"
    p2 = p1 + "<|im_end|><|im_start|>user c d"

    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    u1 = mgr.tokenize(
        [
            TokenizeMsg(
                uid=1,
                text=p1,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    u2 = mgr.tokenize(
        [
            TokenizeMsg(
                uid=2,
                text=p2,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    assert mgr._prefix_cache.prefix_hits == 1

    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "0")
    u2_off = mgr.tokenize(
        [
            TokenizeMsg(
                uid=3,
                text=p2,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    assert torch.equal(u2.input_ids, u2_off.input_ids)
    assert torch.equal(
        u1.input_ids,
        torch.tensor(
            tok.backend_tokenizer.encode(p1, add_special_tokens=False).ids,
            dtype=torch.int32,
        ),
    )
    _ = types  # keep import check clean if needed
