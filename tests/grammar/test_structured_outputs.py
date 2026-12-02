"""End-to-end and unit tests for Issue #100: grammar-constrained decoding for Structured
Outputs and strict tool calling across OpenAI Chat/Completions/Responses and Anthropic Messages."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

try:
    import jsonschema
except ImportError:  # optional dev dependency
    jsonschema = None  # type: ignore[assignment]
import pytest
import torch
from freetoken.core import Batch, Req, SamplingParams, StructuredOutputSpec
from freetoken.engine.sample import LogitsPlan, Sampler, apply_logits_processors
from freetoken.grammar import (
    GrammarCompiler,
    XGrammarBackend,
    allocate_host_bitmask,
    apply_token_bitmask_inplace,
    build_structured_output_spec,
    is_xgrammar_installed,
)
from freetoken.message import TokenizeMsg, UserMsg
from freetoken.scheduler.prefill import ChunkedReq
from freetoken.scheduler.scheduler import Scheduler
from freetoken.server import anthropic_api as A
from freetoken.server import openai_api as OA
from freetoken.server import responses_api as RP
from freetoken.server.anthropic_models import AnthropicMessagesRequest
from freetoken.server.api_models import ChatCompletionRequest, CompletionRequest
from freetoken.spec.dflash.proposer import DFlashProposer
from freetoken.spec.rejection import reject, reject_with_draft_probs
from freetoken.tokenizer.tokenize import TokenizeManager

pytestmark = pytest.mark.skipif(
    not is_xgrammar_installed(), reason="xgrammar not installed"
)


class _CharVocabTokenizer:
    """Minimal deterministic character + special-tag tokenizer for real xgrammar tests."""

    def __init__(self) -> None:
        self._tokens = [
            "<eos>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "\n",
        ] + [chr(i) for i in range(32, 127)]
        self._tok2id = {t: i for i, t in enumerate(self._tokens)}
        self.eos_token_id = 0
        self.unk_token_id = -1
        self.bos_token = None
        self.chat_template = "stub"

    def __len__(self) -> int:
        return len(self._tokens)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False, return_tensors=None):
        ids: list[int] = []
        i = 0
        specials = ("<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>")
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(self._tok2id[text[i]])
                i += 1
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.int64)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in ids:
            tok = self._tokens[int(tid)]
            if skip_special_tokens and tok == "<eos>":
                continue
            out.append(tok)
        return "".join(out)

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        del tokenize, kwargs
        parts = [f"{m['role']}:{m.get('content', '')}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return "\n".join(parts)


def _make_req(sp: SamplingParams, *, prompt_ids=(6, 7), uid: int = 1) -> Req:
    return Req(
        input_ids=torch.tensor(list(prompt_ids), dtype=torch.int32),
        table_idx=uid,
        cached_len=0,
        output_len=128,
        uid=uid,
        sampling_params=sp,
        cache_handle=None,  # type: ignore[arg-type]
    )


def test_json_schema_end_to_end_sampling_always_valid_json():
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    schema = {
        "$defs": {
            "Tag": {"type": "string", "enum": ["work", "home"]},
        },
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": 4},
            "priority": {
                "anyOf": [{"type": "integer", "enum": [1, 2]}, {"type": "null"}]
            },
            "meta": {
                "type": "object",
                "properties": {"tag": {"$ref": "#/$defs/Tag"}},
                "required": ["tag"],
                "additionalProperties": False,
            },
        },
        "required": ["title", "priority", "meta"],
        "additionalProperties": False,
    }
    spec = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "task", "strict": True, "schema": schema},
        }
    )
    assert spec is not None and spec.kind == "json_schema"
    compiled = compiler.compile(spec)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)

    # Drive both greedy and seeded sampling with adversarial logits favoring markdown
    # fences (`) and illegal keys so ONLY grammar masking can guarantee valid JSON.
    for sp in (
        SamplingParams(temperature=0.0, structured_output=spec),
        SamplingParams(temperature=0.9, top_p=0.95, seed=123, structured_output=spec),
    ):
        req = _make_req(sp, uid=1)
        req.grammar_matcher = compiler.create_matcher(compiled)
        gen = torch.Generator().manual_seed(7)
        out_ids: list[int] = []
        for _ in range(120):
            logits = torch.randn(1, vocab, generator=gen)
            logits[0, tok.convert_tokens_to_ids("`")] = (
                50.0  # adversarial markdown fence
            )
            tok_id = int(
                sampler.sample(
                    logits, sampler.prepare(Batch([req], phase="decode"))
                ).item()
            )
            if tok_id == tok.eos_token_id:
                break
            out_ids.append(tok_id)
            assert req.grammar_matcher.accept_token(tok_id)
            req.complete_one()
            if req.grammar_matcher.is_terminated():
                break
        text = tok.decode(out_ids)
        parsed = json.loads(text)
        if jsonschema is not None:
            jsonschema.validate(parsed, schema)
    compiler.shutdown()


def test_strict_schema_validation_and_wire_parity_all_three_apis():
    valid_strict = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    invalid_missing_ap = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    invalid_missing_req = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    invalid_ref = {
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/DoesNotExist"}},
        "required": ["x"],
        "additionalProperties": False,
    }

    class _StubState:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                max_output_tokens=64,
                reasoning_parser=None,
                tool_call_parser="qwen3_coder",
                enable_cache_report=False,
                enable_timings_report=False,
                thinking=None,
                anthropic_inline_system="auto",
                max_completion_prompts=256,
            )
            self.sent: list[TokenizeMsg] = []
            self._uid = 0

        def new_user(self) -> int:
            self._uid += 1
            return self._uid

        async def send_one(self, msg: TokenizeMsg) -> None:
            self.sent.append(msg)

        async def wait_for_ack(self, uid: int):
            from freetoken.message import UserReply

            yield UserReply(
                uid=uid,
                incremental_output='{"answer":"ok"}',
                finished=True,
                prompt_tokens_delta=4,
                completion_tokens_delta=3,
                finish_reason="stop",
            )

    state = _StubState()

    # 1. OpenAI Chat: strict schema rejects invalid schemas with 400 + code="invalid_json_schema".
    for bad in (invalid_missing_ap, invalid_missing_req, invalid_ref):
        req = ChatCompletionRequest.model_validate(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "s", "strict": True, "schema": bad},
                },
            }
        )
        resp = asyncio.run(OA.handle_chat_completion(req, None, state, {}))
        assert resp.status_code == 400
        assert json.loads(resp.body)["error"]["code"] == "invalid_json_schema"

    # OpenAI Chat: guided_choice & structured_outputs accepted and wired to StructuredOutputSpec.
    guided_req = ChatCompletionRequest.model_validate(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "pick"}],
            "guided_choice": ["yes", "no"],
        }
    )
    gspec = OA.chat_request_to_genspec(guided_req, {})
    assert gspec.sampling_params.structured_output is not None
    assert gspec.sampling_params.structured_output.kind == "regex"

    # 2. OpenAI Completions: preserves response_format & attaches structured_output onto TokenizeMsg.
    cmpl_req = CompletionRequest.model_validate(
        {
            "model": "m",
            "prompt": "json:",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "s", "strict": True, "schema": valid_strict},
            },
        }
    )
    cmpl_body = asyncio.run(OA.handle_completion(cmpl_req, None, state, {}))
    assert cmpl_body["choices"][0]["text"] == '{"answer":"ok"}'
    assert state.sent[-1].response_format is not None
    assert state.sent[-1].sampling_params.structured_output is not None
    assert state.sent[-1].sampling_params.structured_output.kind == "json_schema"

    # 3. OpenAI Responses: echoes text.format, preserves tools[].strict, rejects invalid strict schema.
    bad_resp_req = RP.ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": "hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "bad",
                    "strict": True,
                    "schema": invalid_missing_ap,
                }
            },
        }
    )
    bad_r = asyncio.run(RP.handle_responses(bad_resp_req, None, state, {}))
    assert bad_r.status_code == 400
    assert json.loads(bad_r.body)["error"]["code"] == "invalid_json_schema"

    good_resp_req = RP.ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": "hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "ans",
                    "strict": True,
                    "schema": valid_strict,
                }
            },
            "tools": [
                {
                    "type": "function",
                    "name": "lookup",
                    "strict": True,
                    "parameters": valid_strict,
                }
            ],
        }
    )
    good_r = asyncio.run(RP.handle_responses(good_resp_req, None, state, {}))
    assert good_r.status_code == 200
    rbody = json.loads(good_r.body)
    assert rbody["text"]["format"]["type"] == "json_schema"
    assert rbody["text"]["format"]["name"] == "ans"
    assert rbody["text"]["format"]["strict"] is True
    conv_tools = RP._convert_tools(good_resp_req.tools)
    assert conv_tools is not None and conv_tools[0]["function"]["strict"] is True

    # 4. Anthropic Messages: beta output_format accepted, missing schema rejected (400),
    # tools[].strict preserved, and forced tool_choice ("any" / "tool") attaches grammar.
    bad_an = AnthropicMessagesRequest.model_validate(
        {
            "model": "claude",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema"}},
        }
    )
    bad_an_r = asyncio.run(A.handle_anthropic_messages(bad_an, None, state, {}))
    assert bad_an_r.status_code == 400

    beta_an = AnthropicMessagesRequest.model_validate(
        {
            "model": "claude",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "output_format": {
                "type": "json_schema",
                "schema": valid_strict,
                "strict": True,
            },
        }
    )
    beta_spec = A.convert_anthropic_to_genspec(
        beta_an, {}, tool_call_parser="qwen3_coder"
    )
    assert beta_spec.sampling_params.structured_output is not None
    assert beta_spec.sampling_params.structured_output.kind == "json_schema"

    strict_tool_an = AnthropicMessagesRequest.model_validate(
        {
            "model": "claude",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "call it"}],
            "tools": [
                {
                    "name": "get_weather",
                    "input_schema": valid_strict,
                    "strict": True,
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
        }
    )
    tool_spec = A.convert_anthropic_to_genspec(
        strict_tool_an, {}, tool_call_parser="qwen3_coder"
    )
    assert tool_spec.template_tools is not None
    assert tool_spec.template_tools[0]["function"]["strict"] is True
    assert tool_spec.sampling_params.structured_output is not None
    assert tool_spec.sampling_params.structured_output.kind == "structural_tag"


def test_msgpack_wire_roundtrip_and_prefix_cache_preserved():
    schema_with_type_key = {
        "type": "object",
        "properties": {"__type__": {"type": "string"}},
        "required": ["__type__"],
        "additionalProperties": False,
    }
    spec_a = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "a",
                "strict": True,
                "schema": schema_with_type_key,
            },
        }
    )
    spec_b = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "b",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"other": {"type": "integer"}},
                    "required": ["other"],
                    "additionalProperties": False,
                },
            },
        }
    )
    assert spec_a is not None and spec_b is not None

    # Msgpack round-trip for both TokenizeMsg and UserMsg.
    tmsg = TokenizeMsg(
        uid=1, text="hi", sampling_params=SamplingParams(structured_output=spec_a)
    )
    tdec = TokenizeMsg.decoder(TokenizeMsg.encoder(tmsg))
    assert tdec.sampling_params.structured_output == spec_a

    umsg = UserMsg(
        uid=1,
        input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
        sampling_params=SamplingParams(structured_output=spec_a),
    )
    udec = UserMsg.decoder(umsg.encoder())
    assert udec.sampling_params.structured_output == spec_a

    # Prefix-cache preservation: two requests sharing a system prompt with DIFFERENT
    # JSON schemas render byte-identical prompts (no _render_directives mutation!).
    tm = TokenizeManager(_CharVocabTokenizer())
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Extract fields."},
    ]
    u_a, u_b = tm.tokenize(
        [
            TokenizeMsg(
                uid=1,
                text=msgs,
                sampling_params=SamplingParams(structured_output=spec_a),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"schema": schema_with_type_key},
                },
            ),
            TokenizeMsg(
                uid=2,
                text=msgs,
                sampling_params=SamplingParams(structured_output=spec_b),
                response_format={"type": "json_object"},
            ),
        ]
    )
    assert torch.equal(u_a.input_ids, u_b.input_ids)


def test_reasoning_deferral_and_optional_think_grammar():
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    # Forced-reasoning (qwen3 with thinking on): defers grammar until </think>.
    spec = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "r", "strict": True, "schema": schema},
        },
        reasoning_parser="qwen3",
        chat_template_kwargs={"enable_thinking": True},
    )
    assert spec is not None and spec.defer_until_tag == "</think>"

    req = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=1)
    req.grammar_matcher = compiler.create_matcher(compiler.compile(spec))
    req.grammar_think_end_ids = (tok.convert_tokens_to_ids("</think>"),)
    req.grammar_waiting_reasoning_end = True

    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)
    # While waiting for </think>, logits are NOT masked (arbitrary reasoning text allowed).
    plan_during_think = sampler.prepare(Batch([req], phase="decode")).plan
    assert plan_during_think is None

    # Commit reasoning tokens + </think> via real Scheduler._commit_tokens.
    sched = object.__new__(Scheduler)
    sched.eos_token_ids = {0}
    sched.toolcall_anchor_id = None
    sched.tokenizer = tok
    think_ids = torch.tensor(tok.encode("thinking...</think>"), dtype=torch.int64)
    msg, n = sched._commit_tokens(req, think_ids)
    assert n == len(think_ids) and not msg.finished
    assert req.grammar_waiting_reasoning_end is False

    # Immediately after </think>, grammar activates and masks disallowed tokens.
    logits = torch.full((1, vocab), 1.0)
    logits[0, tok.convert_tokens_to_ids("X")] = 100.0  # illegal after </think>
    next_tok = int(
        sampler.sample(logits, sampler.prepare(Batch([req], phase="decode"))).item()
    )
    assert tok.decode([next_tok]) in ("{", " ", "\n", "\t", "\r")

    # Optional-think (ricursive): accepts both direct JSON and <think>...</think>\n{...}.
    opt_spec = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "r", "strict": True, "schema": schema},
        },
        reasoning_parser="ricursive",
        chat_template_kwargs={},
    )
    assert opt_spec is not None and opt_spec.kind == "structural_tag"
    opt_compiled = compiler.compile(opt_spec)
    for sample_str in ('{"ok":true}', '<think>plan</think>\n{"ok":false}'):
        m = compiler.create_matcher(opt_compiled)
        for tid in tok.encode(sample_str):
            assert m.accept_token(tid), (
                f"rejected at {tok.decode([tid])!r} in {sample_str!r}"
            )
        assert m.accept_token(0)
    m_bad = compiler.create_matcher(opt_compiled)
    for tid in tok.encode("<think>plan</think>"):
        assert m_bad.accept_token(tid)
    assert not m_bad.accept_token(tok.convert_tokens_to_ids("X"))
    compiler.shutdown()


def test_strict_and_forced_tool_calling_qwen3_coder_and_json():
    tok = _CharVocabTokenizer()
    compiler = GrammarCompiler(tok, vocab_size=len(tok), stop_token_ids=[0])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    # Forced tool_choice on qwen3_coder must accept valid XML call and reject plain prose.
    forced_qwen3 = build_structured_output_spec(
        tools=tools,
        tool_choice_mode="named:get_weather",
        tool_call_parser="qwen3_coder",
        disable_parallel_tool_use=True,
    )
    assert forced_qwen3 is not None
    m = compiler.create_matcher(compiler.compile(forced_qwen3))
    assert not m.accept_token(tok.convert_tokens_to_ids("H"))  # prose rejected
    valid_xml = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    for tid in tok.encode(valid_xml):
        assert m.accept_token(tid), f"failed on {tok.decode([tid])!r}"
    assert m.accept_token(0)

    # Auto mode with strict: true tool allows plain text OR strictly schema-valid tool call.
    auto_json = build_structured_output_spec(
        tools=tools,
        tool_choice_mode=None,
        tool_call_parser="qwen25",
    )
    assert auto_json is not None
    cg_auto = compiler.compile(auto_json)
    m_text = compiler.create_matcher(cg_auto)
    for tid in tok.encode("Hello!"):
        assert m_text.accept_token(tid)
    assert m_text.accept_token(0)

    m_call = compiler.create_matcher(cg_auto)
    valid_call = (
        '<tool_call>\n{"name":"get_weather","arguments":{"city":"Lyon"}}\n</tool_call>'
    )
    for tid in tok.encode(valid_call):
        assert m_call.accept_token(tid)
    assert m_call.accept_token(0)
    compiler.shutdown()


def test_bitmask_ordering_preserves_sole_valid_eos_under_min_tokens_and_min_p():
    vocab = 32
    logits = torch.full((1, vocab), 2.0)
    logits[0, 5] = 10.0  # disallowed by grammar
    logits[0, 0] = 0.1  # ONLY grammar-valid token (EOS)
    bm = allocate_host_bitmask(1, vocab)
    bm.zero_()
    bm[0, 0] = 1 << 0  # only token 0 (EOS) allowed

    plan = LogitsPlan(
        rows=torch.tensor([0], dtype=torch.int64),
        temps=torch.tensor([[1.0]], dtype=torch.float32),
        grammar_rows=torch.tensor([0], dtype=torch.int64),
        grammar_bitmask=bm,
        min_rows=torch.tensor([0], dtype=torch.int64),
        min_ids=torch.tensor([[0]], dtype=torch.int64),  # min_tokens tries to mask EOS!
        min_p=torch.tensor([[0.5]], dtype=torch.float32),
    )
    out = apply_logits_processors(logits, plan, vocab)
    assert torch.isfinite(out[0, 0])
    assert torch.isinf(out[0, 5]) and out[0, 5] < 0


def test_speculative_verify_chain_bitmask_rollback_and_dflash_topk_filter():
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    spec = StructuredOutputSpec(kind="regex", payload="ab(c|d)")
    compiled = compiler.compile(spec)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)

    a_id, b_id, c_id, d_id, x_id = (
        tok.convert_tokens_to_ids(ch) for ch in ("a", "b", "c", "d", "x")
    )

    # 1. Verify chain with drafts [a (valid), x (illegal), c] -> slot 0 accepts 'a',
    # slot 1 masks out 'x' and picks 'b', matcher rolls back to pre-verify state S_0!
    req = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=1)
    req.grammar_matcher = compiler.create_matcher(compiled, max_rollback_tokens=16)
    batch = Batch([req], phase="verify", rows_per_req=4)
    args = sampler.prepare(batch)
    drafts = torch.tensor([[a_id, x_id, c_id]], dtype=torch.int64)
    sampler.attach_verify_grammar(batch, args, drafts)

    # Verify matcher rolled back cleanly to S_0 (only 'a' is allowed now!).
    bm_check = allocate_host_bitmask(1, vocab)
    req.grammar_matcher.fill_next_token_bitmask(bm_check, 0)
    assert bool((int(bm_check[0, a_id >> 5].item()) >> (a_id & 31)) & 1)
    assert not bool((int(bm_check[0, b_id >> 5].item()) >> (b_id & 31)) & 1)

    # Adversarial target logits favor illegal 'x' at every slot; grammar forces [a, b].
    logits = torch.zeros(4, vocab)
    logits[:, x_id] = 50.0
    out, emitted = reject(logits.clone(), drafts, args, sampler)
    assert int(emitted[0].item()) == 1
    assert out[0, :2].tolist() == [a_id, b_id]

    # Also test reject_with_draft_probs (non-greedy) commits only grammar-legal tokens.
    req_ng = _make_req(
        SamplingParams(temperature=0.7, seed=5, structured_output=spec), uid=2
    )
    req_ng.grammar_matcher = compiler.create_matcher(compiled, max_rollback_tokens=16)
    batch_ng = Batch([req_ng], phase="verify", rows_per_req=4)
    args_ng = sampler.prepare(batch_ng)
    sampler.attach_verify_grammar(batch_ng, args_ng, drafts)
    support = torch.tensor(
        [[[a_id, x_id], [x_id, b_id], [c_id, d_id]]], dtype=torch.int64
    )
    q = torch.tensor([[[0.8, 0.2], [0.9, 0.1], [0.5, 0.5]]], dtype=torch.float32)
    out_ng, em_ng = reject_with_draft_probs(
        logits.clone(), drafts, support, q, args_ng, sampler
    )
    assert int(em_ng[0].item()) == 1
    assert out_ng[0, :2].tolist() == [a_id, b_id]

    # 2. Mid-block </think> during verify: slot 0 unconstrained, slot 1 = </think>,
    # slot 2 activates grammar immediately!
    req_th = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=3)
    req_th.grammar_matcher = compiler.create_matcher(compiled, max_rollback_tokens=16)
    req_th.grammar_think_end_ids = (tok.convert_tokens_to_ids("</think>"),)
    req_th.grammar_waiting_reasoning_end = True
    batch_th = Batch([req_th], phase="verify", rows_per_req=4)
    args_th = sampler.prepare(batch_th)
    end_id = tok.convert_tokens_to_ids("</think>")
    drafts_th = torch.tensor([[x_id, end_id, x_id]], dtype=torch.int64)
    sampler.attach_verify_grammar(batch_th, args_th, drafts_th)
    assert req_th.grammar_waiting_reasoning_end is True  # unchanged until commit!
    logits_th = torch.zeros(4, vocab)
    logits_th[0, x_id] = 10.0  # reasoning text
    logits_th[1, end_id] = 10.0  # </think>
    logits_th[2, x_id] = 50.0  # illegal after </think> -> masked to -inf, picks 'a'!
    out_th, em_th = reject(logits_th, drafts_th, args_th, sampler)
    assert int(em_th[0].item()) == 2
    assert out_th[0, :3].tolist() == [x_id, end_id, a_id]

    # 3. DFlash Phase 2 top-K candidate grammar filter masks illegal candidates & rolls back.
    recorded_unary: list[torch.Tensor] = []

    class _FakeSelector:
        def sample_path(self, cids, unary, pred, pending, temp, greedy, uniforms):
            del pred, pending, temp, greedy, uniforms
            recorded_unary.append(unary.clone())
            best = unary.argmax(dim=-1, keepdim=True)
            toks = cids.gather(-1, best).squeeze(-1)
            probs = torch.softmax(unary, dim=-1)
            return toks, probs

    class _FakeDraft:
        candidate_selector = _FakeSelector()

        def forward_block(self, pending, starts, rows, ring):
            del starts, rows, ring
            return torch.zeros(pending.shape[0] * 4, 8)

        def compute_candidates(self, pred):
            del pred
            cids = torch.tensor(
                [[[x_id, a_id], [x_id, b_id], [x_id, c_id]]], dtype=torch.int64
            )
            unary = torch.tensor(
                [[[50.0, 1.0], [50.0, 1.0], [50.0, 1.0]]], dtype=torch.float32
            )
            return cids, unary

    proposer = object.__new__(DFlashProposer)
    proposer.device = torch.device("cpu")
    proposer.k = 3
    proposer.block = 4
    proposer.draft_config = SimpleNamespace(vocab_size=vocab)
    proposer.dflash_ring = None
    proposer._graphs = {}
    proposer._comm = None
    proposer._tp_info = SimpleNamespace(is_primary=lambda: True)
    proposer.draft = _FakeDraft()

    req_df = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=4)
    req_df.grammar_matcher = compiler.create_matcher(compiled, max_rollback_tokens=16)
    prop = proposer.propose(
        [req_df],
        torch.tensor([4], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
    )
    assert prop.draft_token_ids[0].tolist() == [a_id, b_id, c_id]
    assert torch.isinf(recorded_unary[0][0, 0, 0]) and recorded_unary[0][0, 0, 0] < 0
    # Matcher state rolled back cleanly to S_0 after drafting.
    assert req_df.grammar_matcher.accept_token(a_id)
    compiler.shutdown()


def test_mixed_batch_overlap_barrier_and_compiler_lru_cache():
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    backend = XGrammarBackend(tok, vocab_size=vocab, stop_token_ids=[0])
    compile_calls = 0
    orig_compile = backend.compile

    def _counting_compile(spec):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(spec)

    backend.compile = _counting_compile  # type: ignore[method-assign]
    compiler = GrammarCompiler(tok, vocab_size=vocab, backend=backend)

    spec = StructuredOutputSpec(kind="regex", payload="Z")
    f1 = compiler.compile_async(spec)
    c1 = f1.result(timeout=10)
    f2 = compiler.compile_async(spec)
    c2 = f2.result(timeout=10)
    assert c1 is c2 and compile_calls == 1

    # Mixed batch: constrained + unconstrained + greedy + seeded.
    z_id = tok.convert_tokens_to_ids("Z")
    x_id = tok.convert_tokens_to_ids("X")
    r_gram = _make_req(SamplingParams(temperature=0.8, structured_output=spec), uid=1)
    r_gram.grammar_matcher = compiler.create_matcher(c1)
    r_free = _make_req(SamplingParams(temperature=0.0), uid=2)
    r_seed = _make_req(SamplingParams(temperature=0.8, seed=42), uid=3)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)
    logits = torch.full((3, vocab), -5.0)
    logits[:, x_id] = 20.0
    logits[0, z_id] = 1.0
    toks = sampler.sample(
        logits, sampler.prepare(Batch([r_gram, r_free, r_seed], phase="decode"))
    )
    assert int(toks[0].item()) == z_id
    assert int(toks[1].item()) == x_id

    # Overlap barrier predicate: False for unconstrained / ChunkedReq, True for active constrained.
    free_batch = Batch([r_free], phase="decode")
    gram_batch = Batch([r_gram], phase="decode")
    assert Scheduler._needs_grammar_sync(None) is False
    assert (
        Scheduler._needs_grammar_sync((SimpleNamespace(batch=free_batch), None))
        is False
    )
    assert (
        Scheduler._needs_grammar_sync((SimpleNamespace(batch=gram_batch), None)) is True
    )

    chunked = ChunkedReq(
        input_ids=torch.tensor([6, 7], dtype=torch.int32),
        table_idx=9,
        cached_len=0,
        output_len=16,
        uid=9,
        sampling_params=SamplingParams(structured_output=spec),
        cache_handle=None,  # type: ignore[arg-type]
    )
    chunk_batch = Batch([chunked], phase="prefill")
    assert (
        Scheduler._needs_grammar_sync((SimpleNamespace(batch=chunk_batch), None))
        is False
    )

    # Standalone bitmask applier sanity on multi-row subset.
    sub_logits = torch.ones(2, vocab)
    bm = allocate_host_bitmask(1, vocab)
    bm.zero_()
    bm[0, z_id >> 5] = 1 << (z_id & 31)
    apply_token_bitmask_inplace(
        sub_logits, bm, torch.tensor([1], dtype=torch.int64), vocab
    )
    assert torch.isfinite(sub_logits[0]).all()  # row 0 untouched
    assert torch.isfinite(sub_logits[1, z_id]) and torch.isinf(sub_logits[1, x_id])
    compiler.shutdown()


def test_llguidance_fallback_backend_json_schema_regex_and_rollback():
    from freetoken.grammar import LLGuidanceBackend, is_llguidance_installed

    if not is_llguidance_installed():
        pytest.skip("llguidance not installed")

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab: dict[str, int] = {"<eos>": 0}
    for idx, ch in enumerate(range(33, 127), start=1):
        vocab[chr(ch)] = idx
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>")

    backend = LLGuidanceBackend(hf_tok, vocab_size=len(hf_tok), stop_token_ids=[0])
    schema_spec = StructuredOutputSpec(
        kind="json_schema",
        payload=json.dumps(
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            }
        ),
        strict=True,
    )
    matcher = backend.create_matcher(backend.compile(schema_spec))
    bm = allocate_host_bitmask(1, len(hf_tok))
    matcher.fill_next_token_bitmask(bm, 0)
    open_id = vocab["{"]
    bad_id = vocab["X"]
    assert bool((int(bm[0, open_id >> 5].item()) >> (open_id & 31)) & 1)
    assert not bool((int(bm[0, bad_id >> 5].item()) >> (bad_id & 31)) & 1)

    for ch in '{"ok":true}':
        assert matcher.accept_token(vocab[ch])
    matcher.rollback(5)  # rewind "true}"
    for ch in "false}":
        assert matcher.accept_token(vocab[ch])
    assert matcher.is_terminated() or matcher.accept_token(0)
    assert matcher.is_terminated()

    regex_matcher = backend.create_matcher(
        backend.compile(StructuredOutputSpec(kind="regex", payload="ab"))
    )
    assert not regex_matcher.accept_token(vocab["b"])
    assert regex_matcher.accept_token(vocab["a"])
    assert regex_matcher.accept_token(vocab["b"])
    assert regex_matcher.is_terminated() or regex_matcher.accept_token(0)


def test_attach_grammars_for_batch_does_not_sync_or_shutdown_and_shutdown_does():
    """Regression for Blocker 1: _attach_grammars_for_batch must never call sync_all_ranks
    or engine.shutdown, whereas Scheduler.shutdown must still call both."""
    from freetoken.scheduler.scheduler import Scheduler

    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    spec = StructuredOutputSpec(kind="regex", payload="ab")

    events: list[str] = []

    def _make_sched(is_primary: bool):
        sched = object.__new__(Scheduler)
        sched.config = SimpleNamespace(
            tp_info=SimpleNamespace(is_primary=lambda: is_primary, size=2),
            speculative_num_steps=3,
        )
        sched.device = torch.device("cpu")
        sched.tokenizer = tok
        sched.eos_token_ids = (0,)
        sched._grammar_compiler = compiler
        sched._grammar_futures = {}
        sched._think_end_cache = {}
        sched.sync_all_ranks = lambda: events.append(f"sync:{is_primary}")
        sched.engine = SimpleNamespace(
            sampler=SimpleNamespace(vocab_size=vocab),
            shutdown=lambda: events.append(f"shutdown:{is_primary}"),
        )
        return sched

    r_free = _make_req(SamplingParams(temperature=0.0), uid=1)
    r_gram = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=2)
    batch = Batch([r_free, r_gram], phase="decode")

    s0 = _make_sched(True)
    s1 = _make_sched(False)
    s0._attach_grammars_for_batch(batch)
    assert events == []
    assert r_free.grammar_matcher is None
    assert r_gram.grammar_matcher is not None

    r_gram_r1 = _make_req(
        SamplingParams(temperature=0.0, structured_output=spec), uid=2
    )
    s1._attach_grammars_for_batch(Batch([r_free, r_gram_r1], phase="decode"))
    assert events == []
    assert r_gram_r1.grammar_matcher is None

    orig_sync = torch.cuda.synchronize
    try:
        torch.cuda.synchronize = lambda *_a, **_kw: None  # type: ignore[assignment]
        s0.shutdown()
    finally:
        torch.cuda.synchronize = orig_sync  # type: ignore[assignment]
    assert events == ["sync:True", "shutdown:True"]


def test_tp2_dflash_propose_uses_symmetric_eager_path_and_preserves_seeded_drafting():
    """Regression for Blocker 2 + PR 102/103 merge: on TP=2, both rank 0 (with grammar_matcher)
    and rank 1 (without grammar_matcher) must agree on eager vs CUDA-graph replay while keeping
    PR 102's non-greedy seeded drafting uniforms."""
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    spec = StructuredOutputSpec(kind="regex", payload="abc")
    compiled = compiler.compile(spec)
    a_id, b_id, c_id, x_id = (
        tok.convert_tokens_to_ids(ch) for ch in ("a", "b", "c", "x")
    )

    graph_replays = {"r0": 0, "r1": 0}
    seen_calls: dict[str, dict[str, object]] = {}

    class _FakeGraph:
        def __init__(self, key: str):
            self._key = key

        def replay(self) -> None:
            graph_replays[self._key] += 1

    class _FakeSelector:
        def __init__(self, key: str):
            self._key = key

        def sample_path(self, cids, unary, pred, pending, temp, greedy, uniforms):
            del pred, pending
            seen_calls[self._key] = {
                "temp": temp.tolist(),
                "greedy": greedy.tolist(),
                "uniforms": uniforms.clone(),
                "unary": unary.clone(),
            }
            best = unary.argmax(dim=-1, keepdim=True)
            toks = cids.gather(-1, best).squeeze(-1)
            probs = torch.softmax(unary, dim=-1)
            return toks, probs

    class _FakeDraft:
        def __init__(self, key: str):
            self.candidate_selector = _FakeSelector(key)

        def forward_block(self, pending, starts, rows, ring):
            del starts, rows, ring
            return torch.zeros(pending.shape[0] * 4, 8)

        def compute_candidates(self, pred):
            del pred
            cids = torch.tensor(
                [[[x_id, a_id], [x_id, b_id], [x_id, c_id]]], dtype=torch.int64
            )
            unary = torch.tensor(
                [[[50.0, 1.0], [50.0, 1.0], [50.0, 1.0]]], dtype=torch.float32
            )
            return cids, unary

    def _make_proposer(key: str, is_primary: bool):
        p = object.__new__(DFlashProposer)
        p.device = torch.device("cpu")
        p.k = 3
        p.block = 4
        # Deliberately pass a smaller draft_config.vocab_size to verify matcher.vocab_size guard.
        p.draft_config = SimpleNamespace(vocab_size=vocab - 8)
        p.dflash_ring = None
        p._graphs = {1: _FakeGraph(key)}
        p._in = (
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.float32),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, 3, dtype=torch.float32),
        )
        p._out = (
            torch.zeros(1, 3, dtype=torch.int64),
            torch.zeros(1, 3, 2, dtype=torch.int64),
            torch.zeros(1, 3, 2, dtype=torch.float32),
        )
        p.ctx = SimpleNamespace(dummy_req=SimpleNamespace(table_idx=0))
        p._comm = None
        p._tp_info = SimpleNamespace(is_primary=lambda: is_primary, size=2)
        p.draft = _FakeDraft(key)
        return p

    p0 = _make_proposer("r0", True)
    p1 = _make_proposer("r1", False)

    sp_gram_seed = SamplingParams(temperature=0.8, seed=42, structured_output=spec)
    r0 = _make_req(sp_gram_seed, uid=10)
    r0.grammar_matcher = compiler.create_matcher(compiled)
    r1 = _make_req(sp_gram_seed, uid=10)  # TP rank 1 has no grammar_matcher!

    prop0 = p0.propose([r0], torch.tensor([0]), torch.tensor([0]))
    prop1 = p1.propose([r1], torch.tensor([0]), torch.tensor([0]))

    # Neither TP rank may enter CUDA-graph replay when structured_output is present.
    assert graph_replays == {"r0": 0, "r1": 0}
    # Both ranks kept seeded non-greedy drafting (greedy=False) with identical deterministic uniforms.
    assert seen_calls["r0"]["greedy"] == [False]
    assert seen_calls["r1"]["greedy"] == [False]
    assert torch.equal(seen_calls["r0"]["uniforms"], seen_calls["r1"]["uniforms"])
    # Rank 0 masked illegal candidates and produced grammar-valid drafts + draft support probs.
    assert prop0.draft_token_ids[0].tolist() == [a_id, b_id, c_id]
    assert prop0.draft_support_probs is not None
    assert prop1.draft_support_probs is not None

    # Unconstrained requests still replay CUDA graphs symmetrically on BOTH TP ranks.
    r_free0 = _make_req(SamplingParams(temperature=0.8, seed=42), uid=11)
    r_free1 = _make_req(SamplingParams(temperature=0.8, seed=42), uid=11)
    p0.propose([r_free0], torch.tensor([0]), torch.tensor([0]))
    p1.propose([r_free1], torch.tensor([0]), torch.tensor([0]))
    assert graph_replays == {"r0": 1, "r1": 1}
    compiler.shutdown()


def test_tp2_commit_tokens_stays_symmetric_when_matcher_terminates_before_eos():
    """Regression for Blocker 3: on TP > 1, rank-0-only matcher.is_terminated() must not
    finish a request early before EOS, and EOS must finish both ranks even if ignore_eos=True."""
    from freetoken.scheduler.scheduler import Scheduler

    class _EarlyStopMatcher:
        def __init__(self) -> None:
            self.stopped = False

        def accept_token(self, token_id: int) -> bool:
            if token_id == 7:
                self.stopped = True
            return True

        def is_terminated(self) -> bool:
            return self.stopped

    def _make_sched(tp_size: int):
        s = object.__new__(Scheduler)
        s.config = SimpleNamespace(tp_info=SimpleNamespace(size=tp_size))
        s.eos_token_ids = (0,)
        s.toolcall_anchor_id = -1
        s.cache_manager = SimpleNamespace(note_toolcall_opener=lambda _r: None)
        s._match_stop_str = lambda _r: None
        return s

    spec = StructuredOutputSpec(kind="json_object")
    sp = SamplingParams(temperature=0.0, ignore_eos=True, structured_output=spec)

    # TP=2: token 7 terminates matcher on rank 0, but rank 1 has no matcher -> BOTH stay unfinished.
    s_tp2 = _make_sched(tp_size=2)
    r0 = _make_req(sp, uid=1)
    r0.grammar_matcher = _EarlyStopMatcher()
    r1 = _make_req(sp, uid=1)
    msg0, n0 = s_tp2._commit_tokens(r0, torch.tensor([7], dtype=torch.int64))
    msg1, n1 = s_tp2._commit_tokens(r1, torch.tensor([7], dtype=torch.int64))
    assert (msg0.finished, n0) == (False, 1)
    assert (msg1.finished, n1) == (False, 1)

    # Next step emits EOS (0): BOTH ranks terminate symmetrically despite ignore_eos=True.
    msg0_eos, _ = s_tp2._commit_tokens(r0, torch.tensor([0], dtype=torch.int64))
    msg1_eos, _ = s_tp2._commit_tokens(r1, torch.tensor([0], dtype=torch.int64))
    assert msg0_eos.finished is True and msg0_eos.finish_reason == "stop"
    assert msg1_eos.finished is True and msg1_eos.finish_reason == "stop"

    # Single-rank TP=1 keeps immediate termination when matcher.is_terminated() is True.
    s_tp1 = _make_sched(tp_size=1)
    r_solo = _make_req(sp, uid=2)
    r_solo.grammar_matcher = _EarlyStopMatcher()
    msg_solo, _ = s_tp1._commit_tokens(r_solo, torch.tensor([7], dtype=torch.int64))
    assert msg_solo.finished is True and msg_solo.finish_reason == "stop"


def test_combined_seeded_sampling_and_grammar_verify_matches_decode():
    """Verify PR #102 seeded inverse-CDF sampling + PR #103 grammar bitmasking produce
    bit-identical, schema-valid tokens across decode and DFlash verify (solo and mixed)."""
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    schema = {
        "type": "object",
        "properties": {"v": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
        "required": ["v"],
        "additionalProperties": False,
    }
    spec = StructuredOutputSpec(
        kind="json_schema", payload=json.dumps(schema), strict=True
    )
    compiled = compiler.compile(spec)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)

    # Fixed logits for 4 consecutive positions: non-speculative decode step-by-step.
    gen = torch.Generator().manual_seed(999)
    step_logits = [torch.randn(1, vocab, generator=gen) * 2.0 for _ in range(4)]

    sp = SamplingParams(temperature=0.9, top_p=0.95, seed=12345, structured_output=spec)
    r_dec = _make_req(sp, uid=1)
    r_dec.grammar_matcher = compiler.create_matcher(compiled)
    dec_tokens: list[int] = []
    for step in range(4):
        b = Batch([r_dec], phase="decode")
        args = sampler.prepare(b)
        t = int(sampler.sample(step_logits[step].clone(), args)[0].item())
        dec_tokens.append(t)
        assert r_dec.grammar_matcher.accept_token(t)
        r_dec.append_host(torch.tensor([t], dtype=torch.int32))
        r_dec.device_len += 1

    # DFlash verify with drafts matching dec_tokens[:3] (all-seeded path AND mixed with unseeded).
    drafts_1 = torch.tensor([dec_tokens[:3]], dtype=torch.int64)
    support_1 = drafts_1.unsqueeze(-1)
    q_1 = torch.ones(1, 3, 1, dtype=torch.float32)

    r_ver = _make_req(sp, uid=2)
    r_ver.grammar_matcher = compiler.create_matcher(compiled)
    b_ver = Batch([r_ver], phase="verify", rows_per_req=4)
    args_ver = sampler.prepare(b_ver)
    sampler.attach_verify_grammar(b_ver, args_ver, drafts_1)
    out_ver, em_ver = reject_with_draft_probs(
        torch.cat(step_logits, dim=0), drafts_1, support_1, q_1, args_ver, sampler
    )
    assert int(em_ver[0].item()) == 3
    assert out_ver[0].tolist() == dec_tokens

    # Mixed verify batch (row 0 = unseeded unconstrained, row 1 = seeded grammar-constrained).
    r_unseeded = _make_req(SamplingParams(temperature=0.8), uid=3)
    r_mix = _make_req(sp, uid=4)
    r_mix.grammar_matcher = compiler.create_matcher(compiled)
    b_mix = Batch([r_unseeded, r_mix], phase="verify", rows_per_req=4)
    args_mix = sampler.prepare(b_mix)
    drafts_2 = torch.tensor([[1, 2, 3], dec_tokens[:3]], dtype=torch.int64)
    sampler.attach_verify_grammar(b_mix, args_mix, drafts_2)
    logits_mix = torch.cat(
        [torch.randn(4, vocab, generator=gen), torch.cat(step_logits, dim=0)], dim=0
    )
    support_2 = drafts_2.unsqueeze(-1)
    q_2 = torch.ones(2, 3, 1, dtype=torch.float32)
    out_mix, em_mix = reject_with_draft_probs(
        logits_mix, drafts_2, support_2, q_2, args_mix, sampler
    )
    assert int(em_mix[1].item()) == 3
    assert out_mix[1].tolist() == dec_tokens
    compiler.shutdown()


def test_tokenize_keeps_prompt_directives_when_grammar_backend_unavailable(monkeypatch):
    """Regression for fallback bug: if neither xgrammar nor llguidance is installed,
    TokenizeManager must retain prompt-directive injection instead of dropping guidance."""
    from freetoken.grammar import backend as gbackend
    from freetoken.message import TokenizeMsg
    from freetoken.tokenizer.tokenize import TokenizeManager

    class _RecordingTokenizer:
        chat_template = "dummy"

        def __init__(self) -> None:
            self.seen_messages: list[list[dict[str, object]]] = []

        def apply_chat_template(self, messages, **_kw):
            self.seen_messages.append(messages)
            return "rendered"

    tok = _RecordingTokenizer()
    mgr = TokenizeManager(tok)  # type: ignore[arg-type]

    spec = StructuredOutputSpec(kind="json_object")
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hi"}],
        sampling_params=SamplingParams(structured_output=spec),
        response_format={"type": "json_object"},
    )

    monkeypatch.setattr(gbackend, "is_grammar_available", lambda: True)
    mgr.render_prompt(msg)
    assert len(tok.seen_messages[-1]) == 1  # no directive injected when backend present

    monkeypatch.setattr(gbackend, "is_grammar_available", lambda: False)
    mgr.render_prompt(msg)
    assert len(tok.seen_messages[-1]) == 2  # directive injected when backend absent
    assert "JSON" in str(tok.seen_messages[-1][0]["content"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_triton_bitmask_kernel_matches_cpu_bf16_and_fp32(dtype):
    """Verify Triton _apply_bitmask_kernel matches CPU reference at Qwen3.8 vocab size."""
    vocab = 248320
    gen = torch.Generator().manual_seed(7)
    logits_cpu = torch.randn((4, vocab), generator=gen, dtype=dtype)
    bm_cpu = allocate_host_bitmask(2, vocab)
    bm_cpu.zero_()
    allowed_0 = [0, 31, 32, 1024, 151935, vocab - 1]
    allowed_1 = [1, 33, 65536, 248046, 248069]
    for tid in allowed_0:
        bm_cpu[0, tid >> 5] |= 1 << (tid & 31)
    for tid in allowed_1:
        bm_cpu[1, tid >> 5] |= 1 << (tid & 31)
    rows_cpu = torch.tensor([1, 3], dtype=torch.int64)

    ref = logits_cpu.clone()
    apply_token_bitmask_inplace(ref, bm_cpu, rows_cpu, vocab)

    out_gpu = logits_cpu.cuda()
    apply_token_bitmask_inplace(out_gpu, bm_cpu.cuda(), rows_cpu.cuda(), vocab)
    torch.cuda.synchronize()
    assert torch.equal(out_gpu.cpu(), ref)


def test_speculative_mid_block_eos_does_not_crash_xgrammar_and_rolls_back():
    """Regression for live DFlash2 crash: when EOS is accepted mid-block (slot < k-1),
    neither DFlashProposer._mask_candidates_with_grammar nor Sampler.attach_verify_grammar
    may call fill_next_token_bitmask on a stop-terminated xgrammar matcher, and both must
    roll back cleanly to the pre-block state."""
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    spec = StructuredOutputSpec(
        kind="json_schema", payload=json.dumps(schema), strict=True
    )
    compiled = compiler.compile(spec)
    matcher = compiler.create_matcher(compiled)
    for ch in '{"a":1':
        assert matcher.accept_token(tok.convert_tokens_to_ids(ch))

    close_id = tok.convert_tokens_to_ids("}")
    eos_id = 0
    x_id = tok.convert_tokens_to_ids("x")

    # 1. DFlashProposer._mask_candidates_with_grammar with k=3: slot 0 = '}', slot 1 = EOS, slot 2 = 'x'.
    p = object.__new__(DFlashProposer)
    p.device = torch.device("cpu")
    p.k = 3
    p.block = 4
    p.draft_config = SimpleNamespace(vocab_size=vocab)
    req = _make_req(SamplingParams(temperature=0.0, structured_output=spec), uid=50)
    req.grammar_matcher = matcher
    cids = torch.tensor(
        [[[x_id, close_id], [x_id, eos_id], [x_id, eos_id]]], dtype=torch.int64
    )
    unary = torch.tensor([[[50.0, 1.0], [50.0, 1.0], [50.0, 1.0]]], dtype=torch.float32)
    masked = p._mask_candidates_with_grammar([req], cids, unary)
    assert torch.isinf(masked[0, 0, 0]) and torch.isfinite(masked[0, 0, 1])
    assert torch.isinf(masked[0, 1, 0]) and torch.isfinite(masked[0, 1, 1])
    assert not matcher.is_terminated()  # rolled back cleanly!

    # 2. Sampler.attach_verify_grammar with drafts [close_id, eos_id, x_id] (EOS at slot 1 of 3).
    sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab)
    batch = Batch([req], phase="verify", rows_per_req=4)
    args = sampler.prepare(batch)
    drafts = torch.tensor([[close_id, eos_id, x_id]], dtype=torch.int64)
    sampler.attach_verify_grammar(batch, args, drafts)
    assert not matcher.is_terminated()  # rolled back cleanly!
    logits = torch.zeros(4, vocab)
    logits[:, x_id] = 50.0
    logits[0, close_id] = 10.0
    logits[1, eos_id] = 10.0
    out, emitted = reject(logits, drafts, args, sampler)
    assert out[0, 0].item() == close_id
    assert out[0, 1].item() == eos_id
    assert int(emitted[0].item()) >= 2
    compiler.shutdown()


def _matcher_accepts_text(
    compiler: GrammarCompiler,
    spec: StructuredOutputSpec,
    text: str,
    tok: _CharVocabTokenizer,
) -> bool:
    compiled = compiler.compile(spec)
    matcher = compiler.create_matcher(compiled)
    for tid in tok.encode(text):
        if not matcher.accept_token(tid):
            return False
    return matcher.accept_token(tok.eos_token_id)


def test_schema_canonicalization_preserves_caller_property_order_and_cache_isolation():
    """Regression for Issue #104: canonical_schema_json and _build_tool_spec must preserve
    caller insertion order inside properties (flat, nested, $defs, discriminated anyOf,
    const/enum objects, and strict tool parameters) while keeping cache keys distinct."""
    from freetoken.grammar import canonical_schema_json

    tok = _CharVocabTokenizer()
    compiler = GrammarCompiler(tok, vocab_size=len(tok), stop_token_ids=[0])

    # 1. Flat chain-of-thought-before-decision schema (evidence -> reason -> decision).
    verdict_schema = {
        "type": "object",
        "properties": {
            "evidence": {"type": "string"},
            "reason": {"type": "string"},
            "decision": {"type": "string", "enum": ["OUI", "NON", "INDETERMINE"]},
        },
        "required": ["evidence", "reason", "decision"],
        "additionalProperties": False,
    }
    spec_v = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "verdict",
                "strict": True,
                "schema": verdict_schema,
            },
        }
    )
    assert spec_v is not None
    assert _matcher_accepts_text(
        compiler, spec_v, '{"evidence":"e","reason":"r","decision":"OUI"}', tok
    )
    assert not _matcher_accepts_text(
        compiler, spec_v, '{"decision":"OUI","evidence":"e","reason":"r"}', tok
    )

    # 2. Discriminated anyOf where tag sorts alphabetically after another property.
    disc_schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "in_codebook": {"const": True},
                    "derivation": {"type": "string", "minLength": 1},
                    "evidence": {"type": "string", "minLength": 5},
                },
                "required": ["in_codebook", "derivation", "evidence"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "in_codebook": {"const": False},
                    "derivation": {"const": ""},
                    "evidence": {"const": ""},
                },
                "required": ["in_codebook", "derivation", "evidence"],
                "additionalProperties": False,
            },
        ]
    }
    spec_d = build_structured_output_spec(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "col", "strict": True, "schema": disc_schema},
        }
    )
    assert spec_d is not None
    assert _matcher_accepts_text(
        compiler, spec_d, '{"in_codebook":false,"derivation":"","evidence":""}', tok
    )
    assert _matcher_accepts_text(
        compiler,
        spec_d,
        '{"in_codebook":true,"derivation":"x","evidence":"12345"}',
        tok,
    )

    # 3. Nested objects, $defs, property literally named "properties", and const object literal.
    nested_schema = {
        "$defs": {
            "Inner": {
                "type": "object",
                "properties": {
                    "zebra": {"type": "string"},
                    "alpha": {"type": "integer"},
                },
                "required": ["zebra", "alpha"],
                "additionalProperties": False,
            }
        },
        "type": "object",
        "properties": {
            "properties": {
                "type": "object",
                "properties": {
                    "second": {"$ref": "#/$defs/Inner"},
                    "first": {"type": "string"},
                },
                "required": ["second", "first"],
                "additionalProperties": False,
            },
            "meta": {"const": {"z_key": 1, "a_key": 2}},
        },
        "required": ["properties", "meta"],
        "additionalProperties": False,
    }
    nested_json = canonical_schema_json(nested_schema)
    assert nested_json.index('"zebra"') < nested_json.index('"alpha"')
    assert nested_json.index('"second"') < nested_json.index('"first"')
    assert nested_json.index('"z_key"') < nested_json.index('"a_key"')

    # 4. Cache stability: reordered metadata keywords share key; reordered properties do not.
    same_order_reordered_meta = {
        "additionalProperties": False,
        "required": ["evidence", "reason", "decision"],
        "properties": verdict_schema["properties"],
        "type": "object",
    }
    diff_prop_order = {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["OUI", "NON", "INDETERMINE"]},
            "evidence": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["evidence", "reason", "decision"],
        "additionalProperties": False,
    }
    assert canonical_schema_json(verdict_schema) == canonical_schema_json(
        same_order_reordered_meta
    )
    assert canonical_schema_json(verdict_schema) != canonical_schema_json(
        diff_prop_order
    )

    # 5. Strict tool calls preserve caller parameter property order for both JSON and qwen_xml.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "judge",
                "strict": True,
                "parameters": verdict_schema,
            },
        }
    ]
    spec_json_tool = build_structured_output_spec(
        tools=tools, tool_choice_mode="required", tool_call_parser="qwen25"
    )
    assert spec_json_tool is not None
    assert _matcher_accepts_text(
        compiler,
        spec_json_tool,
        '<tool_call>{"name":"judge","arguments":{"evidence":"e","reason":"r","decision":"OUI"}}</tool_call>',
        tok,
    )
    assert not _matcher_accepts_text(
        compiler,
        spec_json_tool,
        '<tool_call>{"name":"judge","arguments":{"decision":"OUI","evidence":"e","reason":"r"}}</tool_call>',
        tok,
    )

    spec_xml_tool = build_structured_output_spec(
        tools=tools, tool_choice_mode="required", tool_call_parser="qwen3_coder"
    )
    assert spec_xml_tool is not None
    assert _matcher_accepts_text(
        compiler,
        spec_xml_tool,
        "<tool_call><function=judge>\n"
        "<parameter=evidence>e</parameter>\n"
        "<parameter=reason>r</parameter>\n"
        "<parameter=decision>OUI</parameter>\n"
        "</function></tool_call>",
        tok,
    )
    compiler.shutdown()


def test_invalid_grammar_rejected_with_http_400_across_all_apis():
    """Regression for Issue #105: invalid regexes, EBNF, JSON Schema patterns (including
    xgrammar-unsupported lookaheads), and invalid strict tool schemas must return HTTP 400
    at the API boundary rather than silently falling through to HTTP 200 unconstrained output."""

    class _StubState:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                max_output_tokens=64,
                reasoning_parser=None,
                tool_call_parser="qwen3_coder",
                enable_cache_report=False,
                enable_timings_report=False,
                thinking=None,
                anthropic_inline_system="auto",
                max_completion_prompts=256,
            )

        def new_user(self) -> int:
            raise AssertionError("invalid grammar must fail before scheduling")

    state = _StubState()
    bad_pattern = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": "[unclosed("}},
        "required": ["code"],
        "additionalProperties": False,
    }
    bad_backref = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": r"(a)\1"}},
        "required": ["code"],
        "additionalProperties": False,
    }

    # 1. OpenAI Chat Completions
    chat_cases = [
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "s", "strict": True, "schema": bad_pattern},
                },
            },
            "response_format",
            "invalid_json_schema",
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "s",
                        "strict": True,
                        "schema": bad_backref,
                    },
                },
            },
            "response_format",
            "invalid_json_schema",
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "guided_regex": "[unclosed(",
            },
            "guided_regex",
            None,
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "guided_regex": "(?=foo)bar",
            },
            "guided_regex",
            None,
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "guided_grammar": "not valid ebnf ::: (((",
            },
            "guided_grammar",
            None,
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "guided_json": bad_pattern,
            },
            "guided_json",
            "invalid_json_schema",
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "structured_outputs": {"regex": "[unclosed("},
            },
            "structured_outputs",
            None,
        ),
        (
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "required",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "bad_fn",
                            "strict": True,
                            "parameters": bad_pattern,
                        },
                    }
                ],
            },
            "tools",
            "invalid_json_schema",
        ),
    ]
    for payload, exp_param, exp_code in chat_cases:
        req = ChatCompletionRequest.model_validate(payload)
        resp = asyncio.run(OA.handle_chat_completion(req, None, state, {}))
        assert resp.status_code == 400
        err = json.loads(resp.body)["error"]
        assert err["param"] == exp_param
        assert err["code"] == exp_code

    # 2. OpenAI Completions
    for payload in (
        {"model": "m", "prompt": "hi", "guided_regex": "[unclosed("},
        {"model": "m", "prompt": "hi", "guided_grammar": "not valid ebnf ::: ((("},
        {
            "model": "m",
            "prompt": "hi",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "s", "strict": True, "schema": bad_pattern},
            },
        },
    ):
        cmpl_req = CompletionRequest.model_validate(payload)
        cmpl_resp = asyncio.run(OA.handle_completion(cmpl_req, None, state, {}))
        assert cmpl_resp.status_code == 400

    # 3. OpenAI Responses API
    resp_req = RP.ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": "hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "s",
                    "strict": True,
                    "schema": bad_pattern,
                }
            },
        }
    )
    resp_out = asyncio.run(RP.handle_responses(resp_req, None, state, {}))
    assert resp_out.status_code == 400
    assert json.loads(resp_out.body)["error"]["code"] == "invalid_json_schema"
    assert json.loads(resp_out.body)["error"]["param"] == "text.format"

    # 4. Anthropic Messages API
    anth_req = AnthropicMessagesRequest.model_validate(
        {
            "model": "claude",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": bad_pattern}},
        }
    )
    anth_out = asyncio.run(A.handle_anthropic_messages(anth_req, None, state, {}))
    assert anth_out.status_code == 400
    anth_tool_req = AnthropicMessagesRequest.model_validate(
        {
            "model": "claude",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "bad_fn", "input_schema": bad_pattern, "strict": True}],
            "tool_choice": {"type": "tool", "name": "bad_fn"},
        }
    )
    anth_tool_out = asyncio.run(
        A.handle_anthropic_messages(anth_tool_req, None, state, {})
    )
    assert anth_tool_out.status_code == 400


def test_llguidance_frontend_validation_and_ebnf_compile(monkeypatch):
    """Verify llguidance fallback frontend validation and EBNF compilation via submodule."""
    from freetoken.grammar import (
        LLGuidanceBackend,
        SchemaValidationError,
        is_llguidance_installed,
        validate_structured_output_spec,
    )
    from freetoken.grammar import backend as backend_mod

    if not is_llguidance_installed():
        pytest.skip("llguidance not installed")

    monkeypatch.setattr(backend_mod, "is_xgrammar_installed", lambda: False)
    backend_mod._validate_spec_with_backend.cache_clear()

    # Valid GBNF compiles and validates cleanly (regression for gbnf_to_lark module import).
    valid_ebnf = StructuredOutputSpec(
        kind="ebnf", payload='root ::= "yes" | "no"', strict=True
    )
    validate_structured_output_spec(valid_ebnf)

    # LLGuidanceBackend.compile handles kind="ebnf" without TypeError.
    import llguidance

    llg_stub = object.__new__(LLGuidanceBackend)
    llg_stub._llg = llguidance
    compiled_lark = llg_stub.compile(valid_ebnf)
    assert isinstance(compiled_lark, str) and len(compiled_lark) > 0

    # Invalid regex, invalid EBNF, and unsupported structural_tag raise SchemaValidationError.
    with pytest.raises(SchemaValidationError):
        build_structured_output_spec(guided_regex="[unclosed(")
    with pytest.raises(SchemaValidationError):
        build_structured_output_spec(guided_grammar="not valid ::: (((")
    with pytest.raises(SchemaValidationError):
        build_structured_output_spec(
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": ["a"],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            tool_choice_mode="required",
        )


def test_scheduler_grammar_failure_no_retry_and_tp_symmetric_error_reply():
    """Regression for Issue #105:
    1. A compile failure in _attach_grammars_for_batch() must set sticky grammar_failed so
       subsequent decode steps never re-compile synchronously.
    2. Sampler._plan() forces eos_token_id so all TP ranks terminate symmetrically on step 0,
       and _process_last_data() sends ErrorReplyMsg instead of DetokenizeMsg.
    3. GrammarUnavailableError sets sticky grammar_failed without erroring the request so
       prompt-directive fallback remains intact when freetoken[grammar] is not installed.
    """
    from freetoken.grammar import GrammarUnavailableError
    from freetoken.message import DetokenizeMsg, ErrorReplyMsg

    # Part 1 + 2: Unexpected runtime compile failure -> sticky guard + forced EOS + ErrorReplyMsg.
    compile_calls = 0

    class _FailingCompiler:
        def compile(self, spec: StructuredOutputSpec):
            nonlocal compile_calls
            compile_calls += 1
            raise RuntimeError("simulated runtime grammar compile failure")

        def create_matcher(self, compiled, *, max_rollback_tokens: int = 32):
            raise AssertionError("unreachable")

    eos_id = 0
    sched = object.__new__(Scheduler)
    sched.config = SimpleNamespace(
        tp_info=SimpleNamespace(is_primary=lambda: True, size=2),
        speculative_num_steps=0,
        page_size=16,
    )
    sched.eos_token_ids = frozenset({eos_id})
    sched.toolcall_anchor_id = None
    sched._grammar_compiler = _FailingCompiler()
    sched._grammar_futures = {}
    sched.finished_reqs = set()

    bad_spec = StructuredOutputSpec(kind="ebnf", payload="bad :::", strict=True)
    req = _make_req(
        SamplingParams(
            temperature=0.8,
            min_tokens=10,
            min_tokens_stop_ids=[eos_id],
            structured_output=bad_spec,
        ),
        uid=78,
    )
    batch = Batch([req], phase="decode")
    for _ in range(4):
        sched._attach_grammars_for_batch(batch)

    assert compile_calls == 1
    assert req.grammar_failed is True
    assert req.grammar_matcher is None
    assert req.grammar_error is not None and "simulated runtime" in req.grammar_error
    assert req.grammar_force_eos_id == eos_id

    # Sampler._plan() overrides min_tokens and forces eos_id deterministically.
    sampler = Sampler(device=torch.device("cpu"), vocab_size=32)
    args = sampler.prepare(batch)
    logits = torch.full((1, 32), 5.0)
    logits[
        0, eos_id
    ] = -10.0  # model strongly prefers non-EOS, forced EOS must still win
    sampled = sampler.sample(logits, args)
    assert int(sampled[0].item()) == eos_id

    # _process_last_data() frees req symmetrically on EOS and emits ErrorReplyMsg (no DetokenizeMsg).
    sent_batches: list = []
    removed: list[Req] = []
    freed: list[Req] = []

    class _NoopCtx:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    sched.cache_manager = SimpleNamespace(
        lazy_free_region=lambda: _NoopCtx(),
        cache_req=lambda *a, **k: None,
    )
    sched.decode_manager = SimpleNamespace(
        running_reqs=[req],
        remove_req=lambda r: removed.append(r),
    )
    sched.prefill_manager = SimpleNamespace(pending_list=[])
    sched._free_req_resources = lambda r: freed.append(r)
    sched._kv_usage_pages = lambda: (0, 1)
    sched._mamba_slot_usage = lambda: None
    sched._swa_token_usage = lambda: None
    sched._gpu_mem_bytes = lambda: 0
    sched.status_reporter = SimpleNamespace(report_batch=lambda *a, **k: None)
    sched.send_result = lambda msgs: sent_batches.append(list(msgs))

    done_evt = SimpleNamespace(synchronize=lambda: None)
    fwd_in = SimpleNamespace(batch=batch)
    fwd_out = (sampled, sampled, done_evt)
    sched._process_last_data((fwd_in, fwd_out))

    assert removed == [req]
    assert freed == [req]
    assert len(sent_batches) == 1 and len(sent_batches[0]) == 1
    err_msg = sent_batches[0][0]
    assert isinstance(err_msg, ErrorReplyMsg)
    assert not isinstance(err_msg, DetokenizeMsg)
    assert err_msg.uid == 78
    assert err_msg.code == "invalid_json_schema"
    assert "simulated runtime" in err_msg.error

    # Part 3: GrammarUnavailableError sets sticky grammar_failed without erroring or forcing EOS.
    unavail_calls = 0

    def _raise_unavailable():
        nonlocal unavail_calls
        unavail_calls += 1
        raise GrammarUnavailableError("no grammar backend installed")

    sched_unavail = object.__new__(Scheduler)
    sched_unavail.config = SimpleNamespace(
        tp_info=SimpleNamespace(is_primary=lambda: True, size=1),
        speculative_num_steps=0,
    )
    sched_unavail.eos_token_ids = frozenset({eos_id})
    sched_unavail._get_grammar_compiler = _raise_unavailable
    sched_unavail._grammar_futures = {}

    req_fb = _make_req(SamplingParams(structured_output=bad_spec), uid=79)
    fb_batch = Batch([req_fb], phase="decode")
    for _ in range(4):
        sched_unavail._attach_grammars_for_batch(fb_batch)

    assert unavail_calls == 1
    assert req_fb.grammar_failed is True
    assert req_fb.grammar_error is None
    assert req_fb.grammar_force_eos_id is None


def test_tp2_dflash_propose_replays_cuda_graph_for_grammar_batches():
    """Verify DFlashProposer replays captured CUDA graphs for grammar-constrained batches
    on both TP ranks and applies rank-0 candidate grammar filtering post-graph."""
    tok = _CharVocabTokenizer()
    vocab = len(tok)
    compiler = GrammarCompiler(tok, vocab_size=vocab, stop_token_ids=[0])
    spec = StructuredOutputSpec(kind="regex", payload="abc")
    compiled = compiler.compile(spec)
    a_id, b_id, c_id, x_id = (
        tok.convert_tokens_to_ids(ch) for ch in ("a", "b", "c", "x")
    )

    graph_replays = {"r0": 0, "r1": 0}
    seen_uniforms: dict[str, torch.Tensor] = {}

    class _FakeSelector:
        def __init__(self, key: str):
            self._key = key

        def sample_path(self, cids, unary, pred, pending, temp, greedy, uniforms):
            del pred, pending, temp, greedy
            seen_uniforms[self._key] = uniforms.clone()
            best = unary.argmax(dim=-1, keepdim=True)
            toks = cids.gather(-1, best).squeeze(-1)
            probs = torch.softmax(unary, dim=-1)
            return toks, probs

    class _NoEagerDraft:
        def __init__(self, key: str):
            self.candidate_selector = _FakeSelector(key)

        def forward_block(self, *args, **kwargs):
            raise AssertionError(
                "must replay captured CUDA graph instead of eager forward"
            )

        def compute_candidates(self, *args, **kwargs):
            raise AssertionError(
                "must replay captured CUDA graph instead of eager candidates"
            )

    def _make_proposer(key: str, is_primary: bool):
        p = object.__new__(DFlashProposer)
        p.device = torch.device("cpu")
        p.k = 3
        p.block = 4
        p.hidden = 8
        p.dtype = torch.float32
        p.draft_config = SimpleNamespace(vocab_size=vocab)
        p.dflash_ring = None
        p._in = (
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.ones(2, dtype=torch.float32),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2, 3, dtype=torch.float32),
        )
        p._out = (
            torch.zeros(2, 3, dtype=torch.int64),
            torch.zeros(2, 3, 2, dtype=torch.int64),
            torch.zeros(2, 3, 2, dtype=torch.float32),
        )
        p._graph_grammar_bufs = (
            torch.zeros(2, 3, 8, dtype=torch.float32),
            torch.zeros(2, 3, 2, dtype=torch.float32),
        )

        class _FakeGraph:
            def replay(self) -> None:
                graph_replays[key] += 1
                # Populate captured graph outputs as if DFlash forward + LM head ran.
                p._out[1][0].copy_(
                    torch.tensor([[x_id, a_id], [x_id, b_id], [x_id, c_id]])
                )
                p._graph_grammar_bufs[1][0].copy_(
                    torch.tensor([[50.0, 1.0], [50.0, 1.0], [50.0, 1.0]])
                )

        p._graphs = {2: _FakeGraph()}
        p.ctx = SimpleNamespace(dummy_req=SimpleNamespace(table_idx=0))
        p._comm = None
        p._tp_info = SimpleNamespace(is_primary=lambda: is_primary, size=2)
        p.draft = _NoEagerDraft(key)
        return p

    p0 = _make_proposer("r0", True)
    p1 = _make_proposer("r1", False)

    sp = SamplingParams(temperature=0.8, seed=42, structured_output=spec)
    r0 = _make_req(sp, uid=20)
    r0.grammar_matcher = compiler.create_matcher(compiled)
    r1 = _make_req(sp, uid=20)  # TP rank 1 has no grammar_matcher

    prop0 = p0.propose([r0], torch.tensor([0]), torch.tensor([0]))
    prop1 = p1.propose([r1], torch.tensor([0]), torch.tensor([0]))

    assert graph_replays == {"r0": 1, "r1": 1}
    assert prop0.draft_token_ids[0].tolist() == [a_id, b_id, c_id]
    assert prop0.draft_support_probs is not None
    assert prop1.draft_support_probs is not None
    assert torch.equal(seen_uniforms["r0"], seen_uniforms["r1"])
    compiler.shutdown()
