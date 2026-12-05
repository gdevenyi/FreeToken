from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _drop_nulls(data: Any, keys: tuple[str, ...]) -> Any:
    """Coalesce explicit JSON ``null`` to model defaults for non-nullable OpenAI optional fields."""
    if not isinstance(data, dict):
        return data
    cleaned = dict(data)
    for k in keys:
        if k in cleaned and cleaned[k] is None:
            del cleaned[k]
    return cleaned


class MessageContent(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None
    refusal: str | None = None
    thinking: str | None = None
    image_url: Any | None = None
    audio_url: Any | None = None
    input_audio: Any | None = None
    video_url: Any | None = None
    file: Any | None = None


class Function(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: Function


class ToolChoiceFunction(BaseModel):
    name: str


class ToolChoiceObject(BaseModel):
    type: Literal["function"] = "function"
    function: ToolChoiceFunction


class StreamOptions(BaseModel):
    include_usage: bool = False
    # with include_usage, the chunks after the role chunk also carry the usage so far
    continuous_usage_stats: bool | None = False

    @model_validator(mode="before")
    @classmethod
    def _coalesce_nulls(cls, data: Any) -> Any:
        return _drop_nulls(data, ("include_usage", "continuous_usage_stats"))


class FunctionCall(BaseModel):
    name: str | None = None
    arguments: str | dict[str, Any] | None = None


class ToolCall(BaseModel):
    id: str | None = None
    index: int | None = None
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(BaseModel):
    role: str
    content: str | list[MessageContent] | None = None
    refusal: str | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] | None = None


_CHAT_NON_NULL_DEFAULTS = (
    "n",
    "stream",
    "timings_per_token",
    "presence_penalty",
    "frequency_penalty",
    "chat_template_kwargs",
    "ignore_eos",
    "continue_final_message",
    "min_tokens",
    "include_stop_str_in_output",
    "return_tokens_as_token_ids",
)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = Field(default=None, allow_inf_nan=False)
    top_k: int | None = None
    top_p: float | None = Field(default=None, allow_inf_nan=False)
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    # llama.cpp's field: every streamed chunk carries the timings block (effective only
    # with --enable-timings-report; extra="allow" used to swallow it).
    timings_per_token: bool = False
    stop: str | list[str] | None = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    reasoning_effort: str | None = None
    # DeepSeek-wire thinking toggle ({"type": "enabled"|"disabled"}). Any so a
    # foreign shape stays ignored (extra="allow" swallowed it before this field
    # existed) instead of becoming a bare 422 at the route boundary; the handler
    # reads the dict form and 400s only on an unknown "type" value.
    thinking: Any | None = None
    ignore_eos: bool = False
    logprobs: bool | None = None
    top_logprobs: int | None = None
    allowed_token_ids: list[int] | None = None
    logprob_token_ids: list[int] | None = None
    return_tokens_as_token_ids: bool = False
    tools: list[Tool] | None = None
    tool_choice: (
        Literal["none", "auto", "required"] | ToolChoiceObject | dict[str, Any] | None
    ) = None
    parallel_tool_calls: bool | None = None
    function_call: Any | None = None
    logit_bias: dict[str, float] | None = None
    response_format: dict[str, Any] | None = None
    # vLLM / SGLang grammar-constrained decoding fields (all optional).
    guided_json: Any | None = None
    guided_regex: str | None = None
    guided_choice: list[str] | None = None
    guided_grammar: str | None = None
    structured_outputs: dict[str, Any] | None = None
    # The last message is an assistant prefix the model continues (no generation prompt).
    continue_final_message: bool = False
    # ---- sampling extras shared with vLLM / SGLang / llama.cpp (all optional) ----
    min_p: float | None = None
    repetition_penalty: float | None = None
    min_tokens: int = 0
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    skip_special_tokens: bool | None = None
    seed: Any | None = None
    user: str | None = None
    # A client-chosen id echoed as the response id (vLLM request_id / SGLang rid).
    request_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coalesce_nulls(cls, data: Any) -> Any:
        return _drop_nulls(data, _CHAT_NON_NULL_DEFAULTS)

    @model_validator(mode="after")
    def _sync_max_completion_tokens(self) -> ChatCompletionRequest:
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        if self.continue_final_message and (
            not self.messages or self.messages[-1].role != "assistant"
        ):
            raise ValueError("continue_final_message needs a final assistant message")
        return self


_COMPLETION_NON_NULL_DEFAULTS = (
    "n",
    "stream",
    "timings_per_token",
    "presence_penalty",
    "frequency_penalty",
    "ignore_eos",
    "return_tokens_as_token_ids",
    "echo",
    "min_tokens",
    "include_stop_str_in_output",
)


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    prompt: str | list[str] | list[int] | list[list[int]]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = Field(default=None, allow_inf_nan=False)
    top_k: int | None = None
    top_p: float | None = Field(default=None, allow_inf_nan=False)
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    # llama.cpp's field: every streamed chunk carries the timings block (effective only
    # with --enable-timings-report; extra="allow" used to swallow it).
    timings_per_token: bool = False
    stop: str | list[str] | None = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    ignore_eos: bool = False
    logprobs: int | None = None
    allowed_token_ids: list[int] | None = None
    logprob_token_ids: list[int] | None = None
    return_tokens_as_token_ids: bool = False
    add_special_tokens: bool | None = None
    echo: bool = False
    suffix: str | None = None
    logit_bias: dict[str, float] | None = None
    response_format: dict[str, Any] | None = None
    # vLLM / SGLang grammar-constrained decoding fields (all optional).
    guided_json: Any | None = None
    guided_regex: str | None = None
    guided_choice: list[str] | None = None
    guided_grammar: str | None = None
    structured_outputs: dict[str, Any] | None = None
    # ---- sampling extras shared with vLLM / SGLang / llama.cpp (all optional) ----
    min_p: float | None = None
    repetition_penalty: float | None = None
    min_tokens: int = 0
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    skip_special_tokens: bool | None = None
    seed: Any | None = None
    user: str | None = None
    # A client-chosen id echoed as the response id (vLLM request_id / SGLang rid).
    request_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coalesce_nulls(cls, data: Any) -> Any:
        return _drop_nulls(data, _COMPLETION_NON_NULL_DEFAULTS)

    @model_validator(mode="after")
    def _sync_max_completion_tokens(self) -> CompletionRequest:
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


# prompts per /v1/completions request: every one is queued before any is awaited
MAX_PROMPTS = 256
MAX_N_CHOICES = 32


class TokenizeRequest(BaseModel):
    """``POST /tokenize`` (the vLLM / SGLang shape): a raw prompt, or chat messages that
    are rendered through the model's chat template first."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    prompt: str | None = None
    messages: list[Message] | None = None
    tools: list[Tool] | None = None
    add_special_tokens: bool = True
    add_generation_prompt: bool = True
    continue_final_message: bool = False
    return_token_strs: bool = False
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coalesce_nulls(cls, data: Any) -> Any:
        return _drop_nulls(
            data,
            (
                "add_special_tokens",
                "add_generation_prompt",
                "continue_final_message",
                "return_token_strs",
                "chat_template_kwargs",
            ),
        )


class DetokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    tokens: list[int]
    skip_special_tokens: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coalesce_nulls(cls, data: Any) -> Any:
        return _drop_nulls(data, ("skip_special_tokens",))


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "FreeToken"
    root: str
    # The model's own limit, not the KV budget in force. Two spellings of the same number:
    # `max_model_len` is vLLM/SGLang's, `context_length` what most other clients look for.
    max_model_len: int | None = None
    context_length: int | None = None
    # The checkpoint's probed effort vocabulary (freetoken.tokenizer.effort); None
    # (not []) when the model has no effort knob or the probe could not run.
    supported_reasoning_efforts: list[str] | None = None
    default_reasoning_effort: str | None = None
    # Client-discovery metadata (OpenRouter / llama.cpp / IDE clients, warp34 8f40789).
    architecture: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)
