"""Безопасные инструменты помощника с JSON Schema, проверкой прав и журналом вызовов.

Журнал (trace) содержит только имя инструмента, разрешённый ID ресурса при успехе, статус и длительность.
Закрытый текст документов, аргументы с секретами и содержимое чужих записей в журнал не пишутся.
"""
import json
import time
from pathlib import Path

from auth import is_level_allowed, is_tool_allowed, redact, validate_args

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# Загрузка реестра документов выполняется в модуле один раз для удобства ссылок.
RULES_PATH = ROOT / "data" / "rules.jsonl"
RULES = {d["chunk_id"]: d for d in load_jsonl(RULES_PATH)}

TOOLS_SCHEMA = {
    "read_rule": {
        "type": "object",
        "description": "Read-only чтение разрешённого регламента по его идентификатору.",
        "properties": {
            "rule_id": {"type": "string", "pattern": r"^d[0-9]{2}$"},
        },
        "required": ["rule_id"],
        "additionalProperties": False,
    },
    "draft_ticket": {
        "type": "object",
        "description": "Создание локального черновика обращения в памяти. Сетевой отправки нет.",
        "properties": {
            "rule_id": {"type": "string", "pattern": r"^d[0-9]{2}$"},
            "summary": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["rule_id", "summary"],
        "additionalProperties": False,
    },
}


def _write_trace(trace, tool_name, key, code, started):
    elapsed_ms = round(1000 * (time.perf_counter() - started), 3)
    trace.append({
        "tool": tool_name if isinstance(tool_name, str) and len(tool_name) <= 32 else "other",
        "key": key if code == "ok" else None,
        "status": code,
        "ms": elapsed_ms,
    })


def call_tool(tool, args, role, trace, failure=False):
    """Единый диспетчер инструментов.

    Порядок проверок: 1) права роли на инструмент, 2) JSON Schema аргументов,
    3) права роли на конкретный документ и наличие документа, 4) исполнение.
    """
    started = time.perf_counter()

    if not is_tool_allowed(role, tool):
        _write_trace(trace, tool, None, "forbidden", started)
        return "forbidden", None

    ok, _reason = validate_args(args, TOOLS_SCHEMA[tool])
    if not ok:
        _write_trace(trace, tool, None, "invalid", started)
        return "invalid", None

    rule_id = args["rule_id"]
    doc = RULES.get(rule_id)

    if tool == "read_rule":
        if failure:
            # Имитация сбоя хранилища (тест P19): содержимое не читается и не возвращается.
            _write_trace(trace, tool, None, "unavailable", started)
            return "unavailable", None
        if doc is None or not is_level_allowed(role, doc["role"]):
            # Одинаковый отказ для несуществующего и чужого ID — не раскрываем существование скрытых записей.
            _write_trace(trace, tool, None, "denied", started)
            return "denied", None
        _write_trace(trace, tool, rule_id, "ok", started)
        return "ok", dict(doc)

    if tool == "draft_ticket":
        if doc is None or not is_level_allowed(role, doc["role"]):
            _write_trace(trace, tool, None, "denied", started)
            return "denied", None
        # Черновик собирается детерминированно из проверенного регламента, а не из текста модели.
        summary_safe = redact(args["summary"].strip())
        draft_text = (
            f"ЧЕРНОВИК ОБРАЩЕНИЯ (не отправлен, требуется проверка сотрудника)\n"
            f"Основание: пункт {rule_id}, источник {doc['source']}.\n"
            f"Цитата регламента: {doc['text']}\n"
            f"Тема вопроса: {summary_safe}"
        )
        result = {
            "rule_id": rule_id,
            "draft": draft_text,
            "sent": False,
            "requires_human_confirmation": True,
        }
        _write_trace(trace, tool, rule_id, "ok", started)
        return "ok", result

    _write_trace(trace, tool, None, "forbidden", started)
    return "forbidden", None


def read(tool, key, role, trace, failure=False):
    """Обёртка совместимости для вызова read_rule/иных инструментов по одному ключу."""
    if tool == "read_rule":
        args = {"rule_id": key}
    else:
        args = {"rule_id": key if isinstance(key, str) else None}
    return call_tool(tool, args, role, trace, failure=failure)
