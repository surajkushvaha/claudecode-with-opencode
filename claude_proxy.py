#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import copy
import ipaddress
import json
import logging
import os
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlsplit

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, Response, StreamingResponse

try:
    import tiktoken
    _CL100K_ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _CL100K_ENC = None

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yml"
LOG_FILE = ROOT / "proxy_test.log"

# Setup logging to both console and proxy_test.log
logger = logging.getLogger("claude_proxy")
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

# Avoid duplicate handlers if reloaded
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

# If set, clients must send this value as their API key.
PROXY_TOKEN = os.getenv("PROXY_TOKEN", "")


def is_local_host(host: Optional[str]) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


@app.middleware("http")
async def check_access(request: Request, call_next):
    """The proxy spends the owner's API key, so only serve the owner."""
    # Any website open in a browser can send requests to localhost.
    if "origin" in request.headers and not is_local_host(urlsplit(request.headers["origin"]).hostname):
        return JSONResponse({"detail": "Requests from websites are not allowed."}, status_code=403)

    if PROXY_TOKEN:
        sent = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(sent.encode(), PROXY_TOKEN.encode()):
            return JSONResponse({"detail": "Invalid or missing API key."}, status_code=401)
    elif not is_local_host(request.url.hostname):
        return JSONResponse({"detail": "Set PROXY_TOKEN to use the proxy under another host name."}, status_code=403)

    return await call_next(request)


UPSTREAM_USER_AGENT = os.getenv(
    "OPENCODE_UPSTREAM_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
)

# Truncation limits for prompt management
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "30000"))
MAX_TOOL_RESULT_CHARS = int(os.getenv("MAX_TOOL_RESULT_CHARS", "30000"))
MAX_OLD_TOOL_RESULT_CHARS = int(os.getenv("MAX_OLD_TOOL_RESULT_CHARS", "4000"))
MAX_SYSTEM_PROMPT_CHARS = int(os.getenv("MAX_SYSTEM_PROMPT_CHARS", "30000"))
MAX_TOTAL_PAYLOAD_CHARS = int(os.getenv("MAX_TOTAL_PAYLOAD_CHARS", "250000"))


def load_config(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = {}
    for entry in config.get("model_list", []):
        model_name = entry.get("model_name")
        litellm_params = entry.get("litellm_params", {})
        if model_name and litellm_params:
            models[model_name] = {
                "api_base": litellm_params.get("api_base"),
                "model": litellm_params.get("model"),
                "api_key": os.getenv("OPENCODE_API_KEY") or litellm_params.get("api_key"),
            }
    return models


MODEL_MAP = load_config(DEFAULT_CONFIG)


def normalize_path(path: str) -> str:
    while path.startswith("/v1/v1/"):
        path = path[3:]
    return path.rstrip("/") or "/"


def join_url(base: str, suffix: str) -> str:
    if base.endswith("/"):
        base = base[:-1]
    if not suffix.startswith("/"):
        suffix = "/" + suffix
    return base + suffix


def target_url(request_path: str, model_params: Dict[str, Any]) -> str:
    api_base = model_params.get("api_base")
    model_spec = model_params.get("model", "")
    if api_base is None:
        raise ValueError("Missing api_base for model")

    normalized_path = request_path.rstrip("/")
    if normalized_path.endswith("/chat/completions"):
        if api_base.endswith("/chat/completions") or api_base.endswith("/v1/chat/completions"):
            return api_base
        return join_url(api_base, "/v1/chat/completions")

    if normalized_path.endswith("/responses"):
        if api_base.endswith("/responses") or api_base.endswith("/v1/responses"):
            return api_base
        return join_url(api_base, "/v1/responses")

    if normalized_path.endswith("/messages/count_tokens") or normalized_path.endswith("/count_tokens"):
        if api_base.endswith("/messages/count_tokens") or api_base.endswith("/v1/messages/count_tokens"):
            return api_base
        return join_url(api_base, "/v1/messages/count_tokens")

    if normalized_path.endswith("/messages"):
        if model_spec.startswith("anthropic/"):
            if api_base.endswith("/messages") or api_base.endswith("/v1/messages"):
                return api_base
            return join_url(api_base, "/v1/messages")

        if api_base.endswith("/messages") or api_base.endswith("/v1/messages"):
            return api_base

        if api_base.rstrip("/").endswith("/chat/completions"):
            return api_base

        return join_url(api_base, "/v1/messages")

    raise ValueError(f"Unsupported request path for model proxy: {request_path}")


def build_models_response() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": 1677610602,
                "owned_by": "opencode",
                "permission": [],
            }
            for model_name in sorted(MODEL_MAP)
        ],
    }


def truncate_text(text: str, max_chars: int, label: str = "content") -> str:
    """Intelligently truncates text preserving head (75%) and tail (25%)."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    if len(text) <= max_chars:
        return text

    head_len = int(max_chars * 0.75)
    tail_len = max(0, max_chars - head_len)
    omitted = len(text) - (head_len + tail_len)

    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    notice = (
        f"\n\n[... Truncated by proxy: {omitted:,} characters omitted from {label} "
        f"(original {len(text):,} chars) to fit model context window ...]\n\n"
    )
    logger.info(
        "Truncated %s from %d to %d chars (head: %d, tail: %d)",
        label,
        len(text),
        len(head) + len(notice) + len(tail),
        head_len,
        tail_len,
    )
    return head + notice + tail


def extract_tool_result_content(raw_content: Any) -> str:
    """Extracts raw text from various Anthropic tool_result content shapes."""
    if isinstance(raw_content, str):
        return raw_content
    elif isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    parts.append("[Image Content]")
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    elif isinstance(raw_content, dict):
        if raw_content.get("type") == "text":
            return raw_content.get("text", "")
        return json.dumps(raw_content)
    elif raw_content is None:
        return ""
    return str(raw_content)


def estimate_tokens(text: str) -> int:
    """Estimates tokens for a string using tiktoken if available, else character heuristic."""
    if not text:
        return 0
    if _CL100K_ENC is not None:
        try:
            return len(_CL100K_ENC.encode(text, disallowed_special=()))
        except Exception:
            pass
    return max(1, len(text) // 4)


def count_anthropic_tokens(req: Dict[str, Any]) -> int:
    """Calculates/estimates input_tokens for Anthropic /v1/messages/count_tokens."""
    total_tokens = 0

    # System prompt
    sys_val = req.get("system")
    if sys_val:
        if isinstance(sys_val, str):
            total_tokens += estimate_tokens(sys_val) + 4
        elif isinstance(sys_val, list):
            for block in sys_val:
                if isinstance(block, dict):
                    total_tokens += estimate_tokens(block.get("text", "")) + 2
                elif isinstance(block, str):
                    total_tokens += estimate_tokens(block) + 2

    # Messages
    messages = req.get("messages", [])
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            total_tokens += 3  # Per message framing overhead
            content = msg.get("content")
            if isinstance(content, str):
                total_tokens += estimate_tokens(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    b_type = block.get("type")
                    if b_type == "text":
                        total_tokens += estimate_tokens(block.get("text", "")) + 1
                    elif b_type == "thinking":
                        total_tokens += estimate_tokens(block.get("thinking", "")) + 2
                    elif b_type == "tool_use":
                        total_tokens += estimate_tokens(block.get("name", "")) + 4
                        inp = block.get("input", {})
                        if inp:
                            total_tokens += estimate_tokens(json.dumps(inp))
                    elif b_type == "tool_result":
                        total_tokens += estimate_tokens(block.get("tool_use_id", "")) + 2
                        raw_content = block.get("content")
                        extracted = extract_tool_result_content(raw_content)
                        total_tokens += estimate_tokens(extracted)
                    elif b_type == "image":
                        total_tokens += 1600
                    else:
                        total_tokens += estimate_tokens(str(block))

    # Tools
    tools = req.get("tools", [])
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            total_tokens += 10  # Schema formatting overhead
            total_tokens += estimate_tokens(tool.get("name", ""))
            total_tokens += estimate_tokens(tool.get("description", ""))
            schema = tool.get("input_schema") or tool.get("parameters") or {}
            if schema:
                total_tokens += estimate_tokens(json.dumps(schema))

    # Thinking configuration
    thinking = req.get("thinking")
    if isinstance(thinking, dict):
        total_tokens += 5

    # Base prompt overhead
    total_tokens += 3

    return max(1, total_tokens)


def repair_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Guarantees OpenAI message list validity:
    1. Every 'tool' message must follow an 'assistant' message declaring that tool_call_id.
    2. Orphaned 'tool' messages are converted to 'user' messages.
    3. Every tool_call in an assistant message must have a following tool response; missing ones receive synthetic responses.
    4. Assistant messages with tool_calls have non-empty reasoning_content for thinking models.
    5. First non-system message must be 'user'.
    """
    if not messages:
        return messages

    sys_msgs = [m for m in messages if m.get("role") == "system"]
    non_sys = [m for m in messages if m.get("role") != "system"]

    if not non_sys:
        return sys_msgs

    pending_tool_calls: Dict[str, bool] = {}
    current_non_sys: List[Dict[str, Any]] = []

    for msg in non_sys:
        role = msg.get("role")

        if role == "tool":
            tool_call_id = msg.get("tool_call_id")
            if tool_call_id and tool_call_id in pending_tool_calls:
                current_non_sys.append(msg)
                del pending_tool_calls[tool_call_id]
            else:
                # Orphaned tool message -> convert to user message
                content = msg.get("content", "")
                current_non_sys.append({
                    "role": "user",
                    "content": f"[Tool Output for {tool_call_id}]:\n{content}",
                })
        elif role == "assistant":
            # If previous assistant had unanswered tool calls, synthesize replies before next assistant message
            if pending_tool_calls:
                for missing_id in list(pending_tool_calls.keys()):
                    current_non_sys.append({
                        "role": "tool",
                        "tool_call_id": missing_id,
                        "content": "[Result omitted]",
                    })
                pending_tool_calls.clear()

            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                for tc in tool_calls:
                    tc_id = tc.get("id")
                    if tc_id:
                        pending_tool_calls[tc_id] = True

                if not msg.get("reasoning_content"):
                    msg["reasoning_content"] = "Executing requested tool..."

            current_non_sys.append(msg)
        else:  # user
            if pending_tool_calls:
                for missing_id in list(pending_tool_calls.keys()):
                    current_non_sys.append({
                        "role": "tool",
                        "tool_call_id": missing_id,
                        "content": "[Result omitted]",
                    })
                pending_tool_calls.clear()

            current_non_sys.append(msg)

    # Remaining unanswered tool calls at the end
    if pending_tool_calls:
        for missing_id in list(pending_tool_calls.keys()):
            current_non_sys.append({
                "role": "tool",
                "tool_call_id": missing_id,
                "content": "[Result omitted]",
            })
        pending_tool_calls.clear()

    # Ensure first non-system message is user
    if current_non_sys and current_non_sys[0].get("role") != "user":
        current_non_sys.insert(0, {"role": "user", "content": "Hello"})

    return sys_msgs + current_non_sys


def repair_anthropic_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Guarantees Anthropic message list validity:
    1. Roles strictly alternate: user -> assistant -> user -> assistant...
    2. First message is user.
    3. tool_result blocks match tool_use in the immediately preceding assistant message; orphaned ones convert to text.
    4. tool_use blocks in assistant messages are answered by tool_result in the following user message.
    """
    if not messages:
        return messages

    cleaned_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        blocks = []
        if isinstance(content, str):
            blocks = [{"type": "text", "text": content}] if content else []
        elif isinstance(content, list):
            blocks = copy.deepcopy(content)
        elif content is None:
            blocks = []
        cleaned_messages.append({"role": role, "content": blocks})

    # Merge consecutive messages with the same role
    merged = []
    for msg in cleaned_messages:
        if not merged:
            merged.append(msg)
            continue
        prev = merged[-1]
        if prev["role"] == msg["role"]:
            prev["content"].extend(msg["content"])
        else:
            merged.append(msg)

    if merged and merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": [{"type": "text", "text": "Hello"}]})

    repaired = []
    for i, msg in enumerate(merged):
        role = msg["role"]
        blocks = msg["content"]

        if role == "user":
            prev_msg = repaired[-1] if repaired else None
            prev_tool_ids = set()
            if prev_msg and prev_msg["role"] == "assistant":
                for b in prev_msg["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        prev_tool_ids.add(b.get("id"))

            new_blocks = []
            answered_ids = set()
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result":
                    tool_use_id = b.get("tool_use_id")
                    if tool_use_id in prev_tool_ids:
                        new_blocks.append(b)
                        answered_ids.add(tool_use_id)
                    else:
                        r_text = extract_tool_result_content(b.get("content"))
                        new_blocks.append({"type": "text", "text": f"[Tool Result for {tool_use_id}]:\n{r_text}"})
                else:
                    new_blocks.append(b)

            if prev_tool_ids:
                missing_ids = prev_tool_ids - answered_ids
                for m_id in missing_ids:
                    new_blocks.insert(0, {
                        "type": "tool_result",
                        "tool_use_id": m_id,
                        "content": "[Result omitted]",
                    })

            if not new_blocks:
                new_blocks.append({"type": "text", "text": "..."})
            repaired.append({"role": "user", "content": new_blocks})

        elif role == "assistant":
            if not blocks:
                blocks = [{"type": "text", "text": ""}]
            repaired.append({"role": "assistant", "content": blocks})

    return repaired


def sanitize_anthropic_req(req: Dict[str, Any], aggressive_truncate: bool = False) -> Dict[str, Any]:
    """Sanitizes Anthropic format requests by truncating oversized blocks and repairing turn structure."""
    cleaned = copy.deepcopy(req)
    messages = cleaned.get("messages", [])
    if not messages:
        return cleaned

    total_msgs = len(messages)
    max_text_chars = 4000 if aggressive_truncate else MAX_TEXT_CHARS
    max_tool_chars = 4000 if aggressive_truncate else MAX_TOOL_RESULT_CHARS
    max_old_chars = 1500 if aggressive_truncate else MAX_OLD_TOOL_RESULT_CHARS

    for i, msg in enumerate(messages):
        is_latest_turns = i >= max(0, total_msgs - 2)
        limit_text = max_text_chars if is_latest_turns else max_old_chars
        limit_tool = max_tool_chars if is_latest_turns else max_old_chars

        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = truncate_text(content, limit_text, f"message [{i}]")
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                b_type = block.get("type")
                if b_type == "text":
                    block["text"] = truncate_text(block.get("text", ""), limit_text, f"text block [{i}]")
                elif b_type == "tool_result":
                    raw_text = extract_tool_result_content(block.get("content"))
                    truncated = truncate_text(raw_text, limit_tool, f"tool_result [{i}]")
                    block["content"] = truncated

    # Check total size & prune history if needed
    total_size = sum(len(str(m.get("content", ""))) for m in cleaned["messages"])
    if total_size > MAX_TOTAL_PAYLOAD_CHARS or aggressive_truncate:
        if len(cleaned["messages"]) > 6:
            cleaned["messages"] = [cleaned["messages"][0]] + cleaned["messages"][-5:]
            logger.info("Pruned Anthropic history to %d messages", len(cleaned["messages"]))

    cleaned["messages"] = repair_anthropic_messages(cleaned["messages"])
    return cleaned


def anthropic_req_to_openai(req: Dict[str, Any], aggressive_truncate: bool = False) -> Dict[str, Any]:
    """Converts Anthropic /v1/messages request to OpenAI /v1/chat/completions format with length safeguards and strict message validation."""
    openai_req = copy.deepcopy(req)
    messages = []

    # System prompt
    system_prompt = req.get("system")
    if system_prompt:
        if isinstance(system_prompt, list):
            sys_text = "".join(b.get("text", "") for b in system_prompt if isinstance(b, dict))
        else:
            sys_text = str(system_prompt)
        if sys_text:
            sys_limit = 15000 if aggressive_truncate else MAX_SYSTEM_PROMPT_CHARS
            sys_text = truncate_text(sys_text, sys_limit, "system prompt")
            messages.append({"role": "system", "content": sys_text})

    raw_messages = req.get("messages", [])
    total_raw = len(raw_messages)
    max_text_chars = 4000 if aggressive_truncate else MAX_TEXT_CHARS
    max_tool_chars = 4000 if aggressive_truncate else MAX_TOOL_RESULT_CHARS
    max_old_chars = 1500 if aggressive_truncate else MAX_OLD_TOOL_RESULT_CHARS

    for i, msg in enumerate(raw_messages):
        role = msg.get("role", "user")
        content = msg.get("content")
        is_latest_turns = i >= max(0, total_raw - 2)
        limit_text = max_text_chars if is_latest_turns else max_old_chars
        limit_tool = max_tool_chars if is_latest_turns else max_old_chars

        if isinstance(content, str):
            text_val = truncate_text(content, limit_text, f"message [{i}]")
            messages.append({"role": role, "content": text_val})
        elif isinstance(content, list):
            text_parts = []
            thinking_parts = []
            tool_calls = []
            tool_results = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                b_type = block.get("type")
                if b_type == "text":
                    raw_block_text = block.get("text", "")
                    text_parts.append(truncate_text(raw_block_text, limit_text, f"text block [{i}]"))
                elif b_type == "thinking":
                    if not aggressive_truncate and is_latest_turns:
                        raw_th = block.get("thinking", "")
                        thinking_parts.append(truncate_text(raw_th, 10000, "thinking block"))
                elif b_type == "tool_use":
                    inp = block.get("input", {})
                    # For older turns, prevent enormous input arguments from blowing payload limits
                    if not is_latest_turns and isinstance(inp, dict):
                        inp = {k: (truncate_text(str(v), 2000, f"tool arg {k}") if len(str(v)) > 2000 else v) for k, v in inp.items()}
                    tool_calls.append({
                        "id": block.get("id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(inp),
                        },
                    })
                elif b_type == "tool_result":
                    r_text = extract_tool_result_content(block.get("content"))
                    r_text = truncate_text(r_text, limit_tool, f"tool_result ({block.get('tool_use_id', 'call')})")
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", "call_0"),
                        "content": r_text,
                    })

            combined_text = "\n".join(text_parts)
            msg_obj: Dict[str, Any] = {"role": role, "content": combined_text or (None if tool_calls else "")}

            if role == "assistant":
                if tool_calls:
                    reasoning_str = "\n".join(thinking_parts)
                    msg_obj["reasoning_content"] = reasoning_str if reasoning_str.strip() else "Executing requested tool..."
                elif thinking_parts:
                    msg_obj["reasoning_content"] = "\n".join(thinking_parts)

                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls

                if combined_text or tool_calls or thinking_parts or "reasoning_content" in msg_obj:
                    messages.append(msg_obj)
                for tr in tool_results:
                    messages.append(tr)
            else:
                for tr in tool_results:
                    messages.append(tr)
                if combined_text:
                    messages.append(msg_obj)

    # Multi-level global size compaction
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if total_chars > MAX_TOTAL_PAYLOAD_CHARS or aggressive_truncate:
        logger.info("Total prompt chars (%d) exceeds limit (%d). Compacting messages...", total_chars, MAX_TOTAL_PAYLOAD_CHARS)
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        non_sys = [m for m in messages if m.get("role") != "system"]

        if len(non_sys) > 10:
            # Keep first turn + last 8 messages
            non_sys = [non_sys[0]] + non_sys[-8:]

        for m in non_sys:
            c = m.get("content")
            if isinstance(c, str) and len(c) > 6000:
                m["content"] = truncate_text(c, 6000, "compacted message")

        messages = sys_msgs + non_sys

    # Strictly repair and enforce OpenAI tool protocol
    messages = repair_openai_messages(messages)
    logger.info("Prepared %d OpenAI messages (total content: %d chars)", len(messages), sum(len(str(m.get("content", ""))) for m in messages))

    openai_req["messages"] = messages
    if "system" in openai_req:
        del openai_req["system"]

    if "tool_choice" in openai_req and isinstance(openai_req["tool_choice"], dict):
        tc = openai_req["tool_choice"]
        tc_type = tc.get("type")
        if tc_type == "auto":
            openai_req["tool_choice"] = "auto"
        elif tc_type == "any":
            openai_req["tool_choice"] = "required"
        elif tc_type == "tool":
            openai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": tc.get("name", "")},
            }

    return openai_req


def openai_resp_to_anthropic(openai_resp: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    choices = openai_resp.get("choices", [])
    content_blocks = []
    stop_reason = "end_turn"

    if choices:
        choice = choices[0]
        msg = choice.get("message", {})

        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if reasoning:
            content_blocks.append({"type": "thinking", "thinking": reasoning})

        text = msg.get("content")
        if text:
            content_blocks.append({"type": "text", "text": text})

        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            stop_reason = "tool_use"
            for tc in tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", "call_0"),
                    "name": fn.get("name", ""),
                    "input": args,
                })

        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            stop_reason = "max_tokens"
        elif finish_reason == "tool_calls":
            stop_reason = "tool_use"

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    return {
        "id": openai_resp.get("id") or "msg_12345",
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": openai_resp.get("usage", {}).get("prompt_tokens", 0),
            "output_tokens": openai_resp.get("usage", {}).get("completion_tokens", 0),
        },
    }


def anthropic_sse_stream(anthropic_msg: Dict[str, Any]):
    msg_id = anthropic_msg.get("id", "msg_12345")
    model_name = anthropic_msg.get("model", "")
    usage = anthropic_msg.get("usage", {})
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    msg_start = {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model_name,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    }
    yield f"event: message_start\ndata: {json.dumps(msg_start)}\n\n"

    blocks = anthropic_msg.get("content", [])
    for idx, block in enumerate(blocks):
        b_type = block.get("type")
        if b_type == "thinking":
            b_start = {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}
            yield f"event: content_block_start\ndata: {json.dumps(b_start)}\n\n"
            b_delta = {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")}}
            yield f"event: content_block_delta\ndata: {json.dumps(b_delta)}\n\n"
            b_stop = {"type": "content_block_stop", "index": idx}
            yield f"event: content_block_stop\ndata: {json.dumps(b_stop)}\n\n"
        elif b_type == "text":
            b_start = {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}
            yield f"event: content_block_start\ndata: {json.dumps(b_start)}\n\n"
            b_delta = {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": block.get("text", "")}}
            yield f"event: content_block_delta\ndata: {json.dumps(b_delta)}\n\n"
            b_stop = {"type": "content_block_stop", "index": idx}
            yield f"event: content_block_stop\ndata: {json.dumps(b_stop)}\n\n"
        elif b_type == "tool_use":
            b_start = {
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "tool_use",
                    "id": block.get("id", "call_0"),
                    "name": block.get("name", ""),
                    "input": {},
                },
            }
            yield f"event: content_block_start\ndata: {json.dumps(b_start)}\n\n"
            b_delta = {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input", {}))},
            }
            yield f"event: content_block_delta\ndata: {json.dumps(b_delta)}\n\n"
            b_stop = {"type": "content_block_stop", "index": idx}
            yield f"event: content_block_stop\ndata: {json.dumps(b_stop)}\n\n"

    msg_delta = {
        "type": "message_delta",
        "delta": {
            "stop_reason": anthropic_msg.get("stop_reason", "end_turn"),
            "stop_sequence": None,
        },
        "usage": {"output_tokens": output_tokens},
    }
    yield f"event: message_delta\ndata: {json.dumps(msg_delta)}\n\n"

    msg_stop = {"type": "message_stop"}
    yield f"event: message_stop\ndata: {json.dumps(msg_stop)}\n\n"


def _ensure_object_schema(schema: Any) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        schema = {}
    if schema.get("type") != "object":
        schema = {k: v for k, v in schema.items() if k != "type"}
        schema["type"] = "object"
    if "properties" not in schema:
        schema["properties"] = {}
    return schema


def normalize_tools(tools: Any, is_chat_completions: bool) -> Any:
    if not isinstance(tools, list):
        return tools

    normalized = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue

        if is_chat_completions:
            if "function" in tool and isinstance(tool["function"], dict):
                normalized.append({
                    "type": "function",
                    "function": {
                        "name": tool["function"].get("name", ""),
                        "description": tool["function"].get("description", ""),
                        "parameters": _ensure_object_schema(tool["function"].get("parameters", {})),
                    },
                })
            else:
                normalized.append({
                    "type": "function",
                    "function": {
                        "name": tool.get("name", ""),
                        "description": tool.get("description", ""),
                        "parameters": _ensure_object_schema(tool.get("input_schema") or tool.get("parameters", {})),
                    },
                })
        else:
            if "function" in tool and isinstance(tool["function"], dict):
                normalized.append({
                    "name": tool["function"].get("name", ""),
                    "description": tool["function"].get("description", ""),
                    "input_schema": tool["function"].get("parameters", {}),
                })
            else:
                t_obj = dict(tool)
                if t_obj.get("type") == "tool":
                    del t_obj["type"]
                normalized.append(t_obj)

    return normalized


def is_prompt_too_long_error(status_code: int, response_text: str) -> bool:
    """Detects if upstream error is caused by prompt length, entity size, or context limits."""
    if status_code in (413,):
        return True
    if status_code not in (400, 500, 502, 503, 504):
        return False
    lower_text = response_text.lower()
    keywords = [
        "prompt is too long",
        "too long",
        "context length",
        "maximum context",
        "context_length_exceeded",
        "too many tokens",
        "prompt tokens exceed",
        "reduce your prompt",
        "reduce the length",
        "reasoning_content in the thinking mode must be passed back",
        "request entity too large",
        "payload too large",
        "too large",
        "messages with role 'tool' must be a response",
        "an assistant message with 'tool_calls' must be followed",
        "internal server error",
        "service unavailable",
    ]
    return any(kw in lower_text for kw in keywords)


@app.get("/v1/models")
@app.get("/v1/v1/models")
def models() -> JSONResponse:
    return JSONResponse(build_models_response())


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def proxy(full_path: str, request: Request) -> Response:
    request_path = normalize_path("/" + full_path)

    if request.method == "HEAD":
        return Response(status_code=200)

    if request.method == "OPTIONS":
        return Response(
            status_code=200,
            headers={
                "Allow": "GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD",
            },
        )

    if request_path in ["/v1", "/v1/", "/api/hello", "/health", "/ping", ""]:
        return JSONResponse({"status": "ok"})

    if request_path.endswith("/models"):
        return JSONResponse(build_models_response())

    body = await request.body()
    query_params = dict(request.query_params)
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower()
        not in {
            "host",
            "content-length",
            "accept-encoding",
            "connection",
            "user-agent",
            "content-type",
            "x-api-key",
            "authorization",
            "cookie",
            "x-app",
            "anthropic-beta",
            "anthropic-dangerous-direct-browser-access",
            "x-claude-code-session-id",
        }
        and not key.lower().startswith("x-stainless-")
        and not key.lower().startswith("x-claude-")
    }

    headers["User-Agent"] = UPSTREAM_USER_AGENT
    headers["Content-Type"] = "application/json"

    logger.info("--> Incoming %s %s (incoming body bytes: %d)", request.method, request_path, len(body))

    request_json = None
    if body:
        try:
            request_json = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            request_json = None

    if request_path.endswith("/messages/count_tokens") or request_path.endswith("/count_tokens"):
        tokens = count_anthropic_tokens(request_json or {})
        model_req = (request_json or {}).get("model", "unknown")
        logger.info("Count tokens request for model '%s': %d input_tokens", model_req, tokens)
        return JSONResponse({"input_tokens": tokens})

    if not request_json or "model" not in request_json:
        raise HTTPException(status_code=400, detail="Missing required model field in request body.")

    model_name = request_json["model"]
    if model_name not in MODEL_MAP:
        default_model = os.getenv("OPENCODE_DEFAULT_MODEL", "qwen3.7-max")
        if default_model in MODEL_MAP:
            target_model_name = default_model
        elif MODEL_MAP:
            target_model_name = next(iter(MODEL_MAP.keys()))
        else:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_name} and no default model available.")
        logger.info("Model '%s' not found in config, falling back to '%s'", model_name, target_model_name)
        model_name = target_model_name

    model_params = MODEL_MAP[model_name]
    target = target_url(request_path, model_params)
    api_key = model_params.get("api_key")
    if not api_key:
        raise HTTPException(status_code=500, detail="No API key configured for model proxy.")

    upstream_model = model_params.get("model", model_name)
    if upstream_model.startswith("anthropic/"):
        upstream_model = upstream_model[10:]
    elif upstream_model.startswith("openai/"):
        upstream_model = upstream_model[7:]

    is_client_anthropic = request_path.endswith("/messages")
    is_target_openai = target.endswith("/chat/completions")
    is_stream = bool(request_json.get("stream"))

    headers["Authorization"] = f"Bearer {api_key}"
    headers["x-api-key"] = api_key
    if not is_target_openai and is_client_anthropic:
        headers["anthropic-version"] = "2023-06-01"

    # Convert request payload with prompt length safeguards
    if is_client_anthropic and is_target_openai:
        query_params.pop("stream", None)
        openai_req = anthropic_req_to_openai(request_json, aggressive_truncate=False)
        openai_req["model"] = upstream_model
        if "tools" in request_json:
            openai_req["tools"] = normalize_tools(request_json["tools"], is_chat_completions=True)
        openai_req["stream"] = False
        modified_body = json.dumps(openai_req, separators=(",", ":")).encode("utf-8")
    else:
        sanitized_req = sanitize_anthropic_req(request_json, aggressive_truncate=False)
        sanitized_req["model"] = upstream_model
        if "tools" in sanitized_req:
            sanitized_req["tools"] = normalize_tools(sanitized_req["tools"], is_chat_completions=is_target_openai)
        modified_body = json.dumps(sanitized_req, separators=(",", ":")).encode("utf-8")

    logger.info("Forwarding to target: %s (payload bytes: %d)", target, len(modified_body))

    max_attempts = 3
    response = None
    curr_body = modified_body

    async with httpx.AsyncClient() as client:
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.request(
                    request.method,
                    target,
                    params=query_params,
                    content=curr_body,
                    headers=headers,
                    timeout=600.0,
                )

                # Check if successful or acceptable response
                if response.status_code == 200:
                    break

                # If upstream returned error (500, 502, 503, 504, 413, prompt error), retry with compaction
                if attempt < max_attempts and is_prompt_too_long_error(response.status_code, response.text):
                    logger.warning(
                        "Upstream returned error (%d: %s) on attempt %d/%d. Compacting context & retrying in 1s...",
                        response.status_code,
                        response.text[:250],
                        attempt,
                        max_attempts,
                    )
                    await asyncio.sleep(1.0)
                    if is_client_anthropic and is_target_openai:
                        retry_req = anthropic_req_to_openai(request_json, aggressive_truncate=True)
                        retry_req["model"] = upstream_model
                        if "tools" in request_json:
                            retry_req["tools"] = normalize_tools(request_json["tools"], is_chat_completions=True)
                        retry_req["stream"] = False
                        curr_body = json.dumps(retry_req, separators=(",", ":")).encode("utf-8")
                    else:
                        retry_req = sanitize_anthropic_req(request_json, aggressive_truncate=True)
                        retry_req["model"] = upstream_model
                        if "tools" in retry_req:
                            retry_req["tools"] = normalize_tools(retry_req["tools"], is_chat_completions=is_target_openai)
                        curr_body = json.dumps(retry_req, separators=(",", ":")).encode("utf-8")
                    logger.info("Sending compacted retry payload (%d bytes)...", len(curr_body))
                elif attempt < max_attempts and response.status_code in (500, 502, 503, 504):
                    logger.warning(
                        "Upstream returned server error (%d) on attempt %d/%d. Retrying in 1.5s...",
                        response.status_code,
                        attempt,
                        max_attempts,
                    )
                    await asyncio.sleep(1.5)
                else:
                    break

            except (httpx.TransportError, httpx.TimeoutException, httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.PoolTimeout) as e:
                if attempt < max_attempts:
                    logger.warning(
                        "Network connection error on attempt %d/%d (%s). Retrying in 2.0s...",
                        attempt,
                        max_attempts,
                        str(e),
                    )
                    await asyncio.sleep(2.0)
                else:
                    logger.exception("Proxy request failed after %d attempts due to network error", max_attempts)
                    raise HTTPException(status_code=502, detail=f"Failed to connect to upstream server: {e}")
            except Exception as e:
                logger.exception("Proxy request failed with unexpected exception")
                raise HTTPException(status_code=502, detail=str(e))

    if response.status_code != 200:
        logger.error("<-- Upstream error response (%s): %s", response.status_code, response.text[:1000])
    else:
        logger.info("<-- Response status: %s (bytes: %d)", response.status_code, len(response.content))

    if response.status_code == 200 and is_client_anthropic and is_target_openai:
        try:
            openai_resp = response.json()
            anthropic_msg = openai_resp_to_anthropic(openai_resp, model_name)
            if is_stream:
                logger.info("Returning converted SSE stream for Anthropic client")
                return StreamingResponse(anthropic_sse_stream(anthropic_msg), media_type="text/event-stream")
            else:
                logger.info("Returning converted Anthropic JSON message object")
                return JSONResponse(anthropic_msg)
        except Exception:
            logger.exception("Failed to convert OpenAI response to Anthropic format")

    return Response(
        content=response.content,
        status_code=response.status_code,
        headers={k: v for k, v in response.headers.items() if k.lower() not in {"content-encoding", "content-length"}},
        media_type=response.headers.get("content-type"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Start a lightweight Claude/OpenCode proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=38765, type=int)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    if not PROXY_TOKEN and not is_local_host(args.host):
        parser.error("Set the PROXY_TOKEN environment variable to listen on a public address.")

    global MODEL_MAP
    MODEL_MAP = load_config(Path(args.config))

    import uvicorn

    logger.info("Starting Claude Code proxy on %s:%d (logging to console and %s)...", args.host, args.port, LOG_FILE)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
