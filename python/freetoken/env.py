from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Generic, TypeVar


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


T = TypeVar("T")


class EnvVar(BaseEnv, Generic[T]):
    def __init__(self, default_value: T, fn: Callable[[str], T]):
        self.value = default_value
        self.default_value = default_value
        self.fn = fn
        self._name: str | None = None
        self._initial_raw: str | None = None
        super().__init__()

    def _init(self, name: str) -> None:
        self._name = name
        env_value = os.getenv(name)
        self._initial_raw = env_value
        if env_value is not None:
            try:
                self.value = self.fn(env_value)
            except Exception:
                pass

    def current(self) -> T:
        """Read current value, honoring runtime env updates (e.g. tests) as well as direct ``.value`` overrides."""
        if self._name is not None:
            raw = os.getenv(self._name)
            if raw != self._initial_raw:
                if raw is None:
                    return self.default_value
                try:
                    return self.fn(raw)
                except Exception:
                    return self.default_value
        return self.value

    def __bool__(self) -> bool:
        return bool(self.value)

    def __str__(self):
        return str(self.value)


_TO_BOOL = lambda x: x.strip().lower() in ("1", "true", "yes", "on")


def _PARSE_MEM_BYTES(mem: str) -> int:
    mem = mem.strip().upper()
    if not mem[-1].isalpha():
        return int(mem)
    mem = mem.removesuffix("B")
    UNIT_MAP = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(mem[:-1]) * UNIT_MAP[mem[-1]])


ENV_PREFIX = "FREETOKEN_"
EnvInt = partial(EnvVar[int], fn=int)
EnvFloat = partial(EnvVar[float], fn=float)
EnvBool = partial(EnvVar[bool], fn=_TO_BOOL)
EnvOption = partial(EnvVar[bool | None], fn=_TO_BOOL, default_value=None)
EnvMem = partial(EnvVar[int], fn=_PARSE_MEM_BYTES)
EnvStr = partial(EnvVar[str], fn=str)


class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # shell
    SHELL_MAX_TOKENS = EnvInt(2048)
    # None = unset -> resolved from the model's generation_config.json sampling defaults
    # (sglang's sampling_defaults='model'); set the env var to override.
    SHELL_TOP_K = EnvInt(None)
    SHELL_TOP_P = EnvFloat(None)
    SHELL_TEMPERATURE = EnvFloat(None)

    # backend runtime
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)
    # GatedDeltaNet recurrent (SSM) state dtype: float32 (default) | bfloat16 | float16; --mamba-ssm-cache-dtype overrides it.
    # fp32 matches the Qwen3.x configs (mamba_ssm_dtype); fp16/bf16 halves the GDN state
    # pool at some precision cost on the long recurrence (mirrors SGLang's mamba_ssm_dtype).
    MAMBA_SSM_DTYPE = EnvStr("float32")
    # DFlash taps of Qwen3.8-Flash-Next / Qwen4 targets: 1 = via the next layer's attention mix, 0 = stream mean, unset = by model
    DFLASH_TAP_VIA_ATTN_MIX = EnvOption()
    # cap the longest prefill warmup forward; 0 = the engine's own chunk cap
    WARMUP_MAX_LEN = EnvInt(0)
    # cuGraphUpload each decode graph at capture (#697); off keeps the first-launch upload, which
    # replays ~0.2 ms/step faster on Qwen3.8-Flash / RTX 5080 but can block the first launch on a stream WAIT
    GRAPH_UPLOAD = EnvBool(True)
    # seconds between KVSTATS log lines on TP rank 0 (prefix-cache, admission and accept-len counters); 0 = off
    KVSTATS_INTERVAL = EnvFloat(60.0)
    # every N decode/verify steps, copy the QSA selection to the host for the KVSTATS line; 0 = off (no work)
    QSA_SELECTION_STATS = EnvInt(0)
    # max persisting L2 cache window in MiB pinned over the CUDA graph activation pool on sm_80/sm_89+ GPUs (>=16 MiB L2 cap); 0 = off
    L2_PERSIST_MB = EnvInt(32)
    # incremental verified PrefixCache tokenizer splice at non-normalized special-token barriers (tessera #2690)
    TOKENIZE_PREFIX_CACHE = EnvBool(True)
    # zero-copy UVA host-mapped pinned grammar bitmask pool (vllm #71717); 0 = explicit H2D copy fallback
    GRAMMAR_UVA = EnvBool(True)
    # fast CPU grammar bitmask traversal using .tolist()/.numpy() and cached host row maps (sglang #53389 / ik_llama #3116)
    GRAMMAR_FAST_FILTER = EnvBool(True)
    # window-only repetition penalty (0 = full prompt+output HF/vLLM semantics; >0 = last N tokens only, ik_llama #3001)
    REP_PENALTY_WINDOW = EnvInt(0)
    # idle prefill_ahead of just-completed assistant turns into the KV/GDN prefix cache (tqllm 2847e23, opt-in)
    PREFILL_AHEAD = EnvBool(False)
    # comma-separated static prefix file path(s) to warm-prefill & pin at server boot (PolyStrata server.py:5236)
    WARM_START_PREFIX = EnvStr("")
    # row-bucketed prefill workspace/arena sizing and spike trim (magnitude 0b4dd8945)
    PREFILL_ARENA_BUCKET = EnvBool(True)
    # move GPU memory probe off the critical token-delivery path (magnitude b3f4b66c9)
    OFFPATH_MEM_INFO = EnvBool(True)
    # advise OS page cache (POSIX_FADV_DONTNEED) after loading model weights
    FADVISE_DONTNEED = EnvBool(True)
    # drain sticky libcudart errors across loaded RTLD_LOCAL cudart libs after pin/probe calls (kaiLLM engram.py)
    CUDART_ERROR_DRAIN = EnvBool(True)
    # skip redundant D2H copies when demoting unmodified host-restored KV pages (tqllm #180)
    SKIP_RESTORED_KV_D2H = EnvBool(True)
    # decode KV headroom pages reserved per active lane before admitting new concurrent prefills (SmallTide 4619182); 0 = off
    KV_DECODE_HEADROOM_PAGES = EnvInt(32)
    # drain pending SSE/async-disconnect tasks and close iterators cleanly on cancellation (tabbyAPI 2fe91a7)
    SSE_DISCONNECT_DRAIN = EnvBool(True)
    # pre-decode content-hashed LRU vision patch cache in MMProcessor.apply (warp34 vision/ingress.rs)
    MM_PATCH_CACHE = EnvBool(True)
    # vision patch cache budget in MiB (0 = auto host RAM / 64 clamped to [256, 2048] MiB)
    MM_PATCH_CACHE_MB = EnvInt(0)
    # opt-in agentic UX guards (all OFF by default so benchmarks remain 100% untouched unless enabled)
    TOOL_LOOP_GUARD = EnvBool(False)
    THINKING_TEMPERATURE = EnvStr("")
    THINKING_MAX_CODEBLOCKS = EnvInt(0)

    # speculative decoding optimizations (opt/spec-decode)
    # TP>1 sparse top-k all-gather for verify logits (falls back to full gather when grammar/logprobs/penalties/top_k>64 need it)
    DFLASH_SPARSE_VERIFY = EnvBool(True)
    # DFlash2 draft lm_head compression/quantization: vocab_q4 (default) | q4 | off (target verify head stays full-vocab exact, KL=0.0)
    DFLASH_DRAFT_HEAD = EnvStr("vocab_q4")
    # Optional static draft vocab file (.bin int32, .json list, or newline text) for FREETOKEN_DFLASH_DRAFT_HEAD=vocab_q4
    DFLASH_VOCAB_PATH = EnvStr("")
    # Default static compressed draft vocab size when FREETOKEN_DFLASH_VOCAB_PATH is unset (BPE frequency prefix + special tail)
    DFLASH_VOCAB_SIZE = EnvInt(106496)
    # Adaptive speculative draft controller (batch-bucket EMA + calibrated survival pruning + 16-round refresh); 0 = fixed-k (for deterministic KLD)
    ADAPTIVE_DRAFT = EnvBool(True)
    # Speculative batch-size cap: "auto" (default: model/spec-steps/hardware MoE break-even), "0"/"off" (CLI only), or positive int (e.g. "16")
    SPEC_MAX_BATCH = EnvStr("auto")
    # Overlap DFlash2 context KV commit on an auxiliary CUDA stream right after target forward_logits completes
    DFLASH_EARLY_COMMIT = EnvBool(True)
    # Permutation-invariant Philox4x32 Gumbel-Max coupled speculative drafting and verification (KL=0.0, default on)
    GUMBEL_VERIFY = EnvBool(True)
    # Pure-CPU zero-VRAM Suffix Automaton + lazy JSON/diff shadow matcher (Mode A GPU bypass + Mode B tail grafting; KL=0.0, default on)
    SUFFIX_DRAFT = EnvBool(True)
    # Minimum suffix match length (tokens) for CPU suffix draft proposals
    SUFFIX_MIN_MATCH = EnvInt(4)
    # Minimum suffix match length (tokens) required to bypass the GPU DFlash2 forward pass completely
    SUFFIX_BYPASS_MIN = EnvInt(6)
    # Enable lazy JSON-escaped / unified-diff ShadowSam when FREETOKEN_SUFFIX_DRAFT=1
    SUFFIX_SHADOW = EnvBool(True)
    # Fuse DFlash2 grouped_conv.finish + residual add + RMSNorm into 1 launch (-2*num_layers launches/draft)
    DFLASH_FUSED_CONV_NORM = EnvBool(True)
    # 1-launch Triton DFlash committed block & accept-pack kernel (replaces multi-op eq/cumprod/sum/cat)
    DFLASH_FUSED_COMMIT = EnvBool(True)
    # DFlash2 ring-attention query sub-group split for sm_89 register-spill avoidance (4 = TensorFold G_SUB=4; 0 = off)
    DFLASH_GSUB = EnvInt(4)

    # MoE / FP8 / sm_89 optimizations (opt/moe-fp8-sm89)
    # W8A16 Marlin MoE for 128x128 block-FP8 and per-channel FP8 experts on sm_80..sm_99 (0 = Triton fallback)
    FP8_MOE_MARLIN = EnvBool(True)
    # Opt-in 2x-rate FP16-accumulate MMA path in sm_89 NVFP4 MoE prefill (2^-7 prescaled, per-K32 fp32 widening; 0 = BF16/FP32-acc default)
    NVFP4_SM89_F16ACC = EnvBool(False)
    # Fuse gated activation (SwiGLU/GeGLU) into sm_89 NVFP4 MoE gate_up prefill epilogue (0 = separate gated_act_and_mul)
    NVFP4_FUSED_SWIGLU = EnvBool(True)
    # L2-hot down-proj epilogue + discard.global.L2 on dead NVFP4 MoE prefill scratch lines on sm_80+ (0 = off)
    NVFP4_L2_DISCARD = EnvBool(True)
    # 142-SM / 96 MiB L2 Ada (sm_89) micro-tuning: wave-floored Split-K, L2 swizzle=16, Marlin wave-2 persistent launch, streaming L2 eviction hints (0 = off)
    SM89_WAVE_TUNE = EnvBool(True)
    # 1D-stream hc_combine_norm + fused router/top-k/EP-remap/shared-gate kernel in Qwen4ExpMoE (0 = split path)
    FUSED_ROUTER = EnvBool(True)

    # GDN linear-attention optimizations (P0 #7)
    GDN_DEFERRED_COMMIT = EnvBool(True)
    # Static SM89-tuned FLA Triton tiles in l2norm/chunk_o (0 = generic FLA path)
    FLA_AUTOTUNE_SM89 = EnvBool(True)
    GDN_HIGH_SM_SPLIT = EnvBool(True)

    # PLE n-gram & last-chunk prefill optimizations (P0 #10, #11b)
    # Opt-in fused PLE Triton kernel (off by default: regresses sm_89 C=1 decode speed and KLD vs unfused path)
    PLE_FUSED = EnvBool(False)
    PLE_THP = EnvBool(True)
    PLE_ODIRECT = EnvBool(True)
    LAST_CHUNK_CROP = EnvBool(True)

    # CUDA host-gated sync event pool & small pinned staging (P0 #11a)
    CUDA_EVENT_POOL = EnvBool(True)

    # TP=2 PCIe AllReduce upgrades (P1 #14)
    PCIE_AR_FP32_ACC = EnvBool(True)
    PCIE_AR_FUSED_NORM = EnvBool(False)

    # QSA attention, indexer, and host KV compression toggles
    # Coalesced (BLOCK_N, D) + tl.trans() K-tile loads and empty-split early exit in QSA Triton attend
    QSA_COALESCED_K = EnvBool(True)
    # Bypass QSA sparse selection/gather and run dense causal paged attention on prefill batches with max_seq_len <= threshold; 0 = off
    QSA_DENSE_BYPASS = EnvInt(2048)
    # Exact union-grouped QSA sparse prefill (groups consecutive query rows of one request to share K/V loads; KL=0.0)
    QSA_UNION_PREFILL = EnvBool(True)
    # Group concurrent decode/verify requests sharing >=128 physical prefix pages to load shared compressed index keys once
    QSA_SHARED_PREFIX_INDEX = EnvBool(True)
    # 1-pass 12-bit top histogram + early-exit refinement in QSA block top-k selection
    QSA_HIST_TOPK = EnvBool(True)
    # Opt-in TurboQuant cold-page compression in QSA host KV arena (default 0; KLD-gated)
    KV_HOST_TURBOQUANT = EnvBool(False)
    # Bit width for TurboQuant cold-page host KV compression (2, 2.5, 3, 3.5, 4)
    KV_HOST_TURBOQUANT_BITS = EnvFloat(3.5)

    def __new__(cls):
        # single instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr_value = getattr(self, attr_name)
            assert isinstance(attr_value, BaseEnv)
            attr_value._init(f"{ENV_PREFIX}{attr_name}")


def env_bool(name: str, default: bool) -> bool:
    """Read a boolean ``FREETOKEN_*`` environment toggle dynamically (honors runtime monkeypatching)."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return _TO_BOOL(raw)


ENV = EnvClassSingleton()
