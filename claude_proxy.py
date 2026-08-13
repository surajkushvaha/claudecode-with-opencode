#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, Response, StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("claude_proxy")

app = FastAPI()

ROOT = Path(__file__).resolve().parent;
DEFAULT_CONFIG = ROOT / "config.yml"

UPSTREAM_USER_AGENT = os.getenv(
    "OPENCODE_UPSTREAM_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
)


def load_config(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    config = yaml.safe_load(path.read_text())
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


def anthropic_req_to_openai(req: Dict[str, Any]) -> Dict[str, Any]:
    openai_req = dict(req)
    messages = []

    system_prompt = req.get("system")
    if system_prompt:
        if isinstance(system_prompt, list):
            sys_text = "".join(b.get("text", "") for b in system_prompt if isinstance(b, dict))
        else:
            sys_text = str(system_prompt)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    raw_messages = req.get("messages", [])
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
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
                    text_parts.append(block.get("text", ""))
                elif b_type == "thinking":
                    thinking_parts.append(block.get("thinking", ""))
                elif b_type == "tool_use":
                    tool_calls.append({
                        "id": block.get("id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    })
                elif b_type == "tool_result":
                    r_content = block.get("content", "")
                    if isinstance(r_content, list):
                        r_text = "".join(b.get("text", "") for b in r_content if isinstance(b, dict))
                    else:
                        r_text = str(r_content)
                    # record tool result; tool_call_id may be missing — we'll reconcile below
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": r_text,
                    })

            combined_text = "\n".join(text_parts)
            msg_obj: Dict[str, Any] = {"role": role, "content": combined_text}
            
            if thinking_parts:
                msg_obj["reasoning_content"] = "\n".join(thinking_parts)
                
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
                
            # For OpenAI, tool messages must immediately follow the assistant message with tool_calls.
            # Anthropic bundles tool_results and user text in the same user message.
            if role == "user":
                for tr in tool_results:
                    messages.append(tr)
                if combined_text:
                    messages.append(msg_obj)
            else:
                if combined_text or tool_calls or thinking_parts:
                    messages.append(msg_obj)
                for tr in tool_results:
                    messages.append(tr)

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
                "function": {"name": tc.get("name", "")}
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
    # OpenAI chat/completions requires parameters to be a JSON schema with
    # top-level "type": "object". Anthropic server tools (e.g. web_search)
    # may ship input_schema without a "type", or an empty {}.
    if not isinstance(schema, dict):
        schema = {}
    if schema.get("type") != "object":
        schema = {k: v for k, v in schema.items() if k != "type"}
        schema["type"] = "object"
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


@app.get("/v1/models")
@app.get("/v1/v1/models")
def models() -> JSONResponse:
    return JSONResponse(build_models_response())


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy(full_path: str, request: Request) -> Response:
    request_path = normalize_path("/" + full_path)

    if request_path in ["/v1", "/v1/"]:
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
            "x-app",
            "anthropic-beta",
            "anthropic-dangerous-direct-browser-access",
            "anthropic-version",
            "x-claude-code-session-id",
        }
        and not key.lower().startswith("x-stainless-")
        and not key.lower().startswith("x-claude-")
    }

    headers["User-Agent"] = UPSTREAM_USER_AGENT
    headers["Content-Type"] = "application/json"

    logger.info("Proxy request: %s %s", request.method, request_path)
    logger.info("Outgoing User-Agent: %s", headers.get("User-Agent"))
    logger.info("Query params: %s", query_params)
    logger.info("Request headers: %s", {k: v for k, v in headers.items() if k.lower() != 'authorization'})
    logger.info("Request body: %s", body.decode('utf-8', errors='replace'))

    request_json = None
    modified_body = body
    if body:
        try:
            request_json = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            request_json = None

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

    if is_client_anthropic and is_target_openai:
        query_params.pop("stream", None)
        openai_req = anthropic_req_to_openai(request_json)
        if "tools" in request_json:
            openai_req["tools"] = normalize_tools(request_json["tools"], is_chat_completions=True)
        openai_req["stream"] = False
        modified_body = json.dumps(openai_req, separators=(",", ":")).encode("utf-8")
    else:
        if "tools" in request_json:
            request_json["tools"] = normalize_tools(request_json["tools"], is_chat_completions=is_target_openai)
        modified_body = json.dumps(request_json, separators=(",", ":")).encode("utf-8")

    headers["Authorization"] = f"Bearer {api_key}"
    headers["x-api-key"] = api_key
    headers["Content-Type"] = "application/json"
    logger.info("Forwarding to target: %s", target)
    logger.info("Forward request headers: %s", {k: v for k, v in headers.items() if k.lower() != 'authorization'})
    logger.info("Modified outgoing body: %s", modified_body.decode('utf-8', errors='replace'))

    try:
        async with httpx.AsyncClient() as client:
            response = await client.request(
                request.method,
                target,
                params=query_params,
                content=modified_body,
                headers=headers,
                timeout=60.0,
            )
    except Exception as e:
        logger.exception("Proxy request failed")
        raise HTTPException(status_code=502, detail=str(e))

    logger.info("Response status: %s", response.status_code)
    logger.info("Response headers: %s", dict(response.headers))
    logger.info("Response body: %s", response.text[:2000])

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
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=38765, type=int)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    global MODEL_MAP
    MODEL_MAP = load_config(Path(args.config))

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
