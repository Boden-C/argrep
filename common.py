"""Shared JSONL, local checkpoints, and chat-completions I/O."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def compact(value):
    """Encode a single JSON value without extra whitespace."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_jsonl(path):
    """Load a JSONL file of objects."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            rows.append(row)
    return rows


def read_by_id(path):
    """Index JSONL rows by unique, nonempty string IDs."""
    rows = {}
    for row in read_jsonl(path):
        essay_id = row.get("id")
        if not isinstance(essay_id, str) or not essay_id.strip() or essay_id in rows:
            raise ValueError(f"{path}: invalid or duplicate ID {essay_id!r}")
        rows[essay_id] = row
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def read_essays(path):
    """Load essays and check that prompt IDs consistently identify prompt text."""
    rows = read_by_id(path)
    prompts = {}
    for essay_id, row in rows.items():
        for key in ("prompt_id", "prompt", "essay"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{path}: {essay_id!r} needs a nonempty {key!r}")
        if not isinstance(row.get("scores"), dict):
            raise ValueError(f"{path}: {essay_id!r} needs a scores object")
        if prompts.setdefault(row["prompt_id"], row["prompt"]) != row["prompt"]:
            raise ValueError(f"{path}: inconsistent text for prompt {row['prompt_id']!r}")
    return rows


def write_jsonl(path, rows):
    """Write a new JSONL file after all rows have been generated and serialized."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    lines = [compact(row) + "\n" for row in rows]
    with path.open("x", encoding="utf-8") as handle:
        handle.writelines(lines)


def run_signature(args, paths):
    """Fingerprint a resumable command and its input contents."""
    options = {k: v for k, v in vars(args).items() if k not in {"output", "resume", "workers", "timeout"}}
    options = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    source_hashes = [hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
                     for path in (__file__, *paths)]
    return hashlib.sha256(compact([options, source_hashes]).encode()).hexdigest()


def run_rows(path, tasks, process, key, workers, signature=None):
    """Run tasks in order, optionally saving completed rows for an identical rerun."""
    if signature is None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            write_jsonl(path, pool.map(process, tasks))
        return
    path = Path(path)
    exists = path.exists()
    tasks = tuple(tasks)
    pending = set(tasks)
    if exists:
        for row in read_jsonl(path):
            row_key = key(row)
            if row.get("_run") != signature or row_key not in pending:
                raise ValueError(f"{path}: checkpoint does not match the requested run")
            pending.remove(row_key)
    with path.open("a" if exists else "x", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(process, (task for task in tasks if task in pending)):
            handle.write(compact({**row, "_run": signature}) + "\n")
            handle.flush()


class RetryableChatError(RuntimeError):
    """A transport or server failure that may succeed on another attempt."""


def backoff(attempt, total):
    """Pause briefly before retrying a transient failure."""
    if attempt + 1 < total:
        sleep(min(2**attempt, 8))


def add_model_args(parser):
    """Add OpenAI-compatible endpoint and decoding options."""
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--chat-options", type=json.loads, default={}, metavar="JSON", help="Extra request fields or overrides")


def answer_text(content):
    """Extract the final answer from text or compatible text parts."""
    if isinstance(content, list):
        content = "\n".join(part["text"] for part in content if isinstance(part, dict)
                            and part.get("type") in {"text", "output_text"} and isinstance(part.get("text"), str))
    if not isinstance(content, str):
        raise ValueError("empty or non-text completion")
    answer = content.strip()
    if not answer.startswith(("{", "```")) and "</think>" in answer:
        answer = answer.partition("</think>")[2].strip()
    lines = answer.splitlines()
    if len(lines) >= 3 and lines[0].lower() in {"```", "```json"} and lines[-1] == "```":
        answer = "\n".join(lines[1:-1])
    return answer


def chat_json(args, messages):
    """Return the JSON object in a chat completion's final answer."""
    if not isinstance(args.chat_options, dict):
        raise ValueError("--chat-options must be a JSON object")
    if {"model", "messages", "stream"} & args.chat_options.keys():
        raise ValueError("--chat-options cannot set model, messages, or stream")
    body = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        **args.chat_options,
    }
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get(args.api_key_env):
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=compact({key: value for key, value in body.items() if value is not None}).encode(),
        headers=headers,
    )
    try:
        with urlopen(request, timeout=args.timeout) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        if choice.get("finish_reason") in {"length", "content_filter"}:
            raise ValueError(f"completion ended with {choice['finish_reason']}")
        result = json.loads(answer_text(answer))
        if not isinstance(result, dict):
            raise ValueError("completion must be a JSON object")
        return result
    except HTTPError as exc:
        error = RetryableChatError if exc.code in {408, 429} or 500 <= exc.code < 600 else RuntimeError
        raise error(f"chat endpoint returned HTTP {exc.code}: {exc.read(512).decode(errors='replace')}") from exc
    except (OSError, HTTPException) as exc:
        raise RetryableChatError(f"chat transport error: {exc}") from exc
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"invalid chat response: {exc}") from exc
