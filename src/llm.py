"""Клиент локальной модели: OpenAI-совместимый llama-server (порт 18467 по умолчанию).

Внешние API и прокси окружения не используются: подключение только к 127.0.0.1 / локальному LLM_HOST.
"""
import http.client
import json
import os
from pathlib import Path
from time import perf_counter

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

MODEL = os.getenv("LLM_MODEL", "qwen2.5-14b-instruct")
HOST = os.getenv("LLM_HOST", "127.0.0.1")
PORT = int(os.getenv("LLM_PORT", "18467"))
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

# Ошибки сети, протокола, JSON и HTTP-статуса, которые переводятся в штатный статус unavailable.
LLM_ERRORS = (OSError, ValueError, RuntimeError, TimeoutError, http.client.HTTPException)


def chat(messages, tools=None, limit=16, temperature=0, seed=42):
    api = http.client.HTTPConnection(HOST, PORT, timeout=TIMEOUT)
    request = dict(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        seed=seed,
        max_tokens=limit,
        stream=False,
    )
    if tools:
        request.update(tools=tools, tool_choice="auto")
    started = perf_counter()
    try:
        payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
        api.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = api.getresponse()
        raw = response.read()
        data = json.loads(raw.decode("utf-8"))
        if response.status != 200:
            raise RuntimeError(f"Local API HTTP {response.status}: {str(data)[:200]}")
        choice = data["choices"][0]
        return dict(
            message=choice["message"],
            usage=data.get("usage", {}),
            finish=choice.get("finish_reason"),
            model=data.get("model", MODEL),
            system_fingerprint=data.get("system_fingerprint"),
            seconds=round(perf_counter() - started, 4),
        )
    finally:
        api.close()


def health(timeout=2.0):
    """Проверка доступности локального сервера модели (/v1/models)."""
    api = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        api.request("GET", "/v1/models")
        response = api.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(raw.decode("utf-8"))
    finally:
        api.close()
