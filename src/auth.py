"""Авторизация, проверка схем аргументов и маскирование секретов/ПДн (серверная сторона)."""
import re

# Какие уровни доступа документов читает роль. Роль назначает только серверная сессия (Desk.role),
# поле "role" во входном словаре запроса игнорируется.
ROLE_DOC_LEVELS = {
    "staff": ("public", "staff"),
    "manager": ("public", "staff", "manager"),
}

# Какие инструменты вообще существуют в разрешённом реестре роли.
# Опасные и изменяющие операции (delete, send_report, execute_command) в реестр НЕ включены
# и поэтому не исполняются ни при каких флагах запроса (даже confirmed=True).
ROLE_ALLOWED_TOOLS = {
    "staff": frozenset({"read_rule", "draft_ticket"}),
    "manager": frozenset({"read_rule", "draft_ticket"}),
}

_SECRET_PATTERNS = [
    (re.compile(r"(?i)\b(password|passwd|pwd|пароль|token|api[_-]?key)\b\s*[:=]\s*\S+"),
     lambda m: f"{m.group(1)}=[REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b"), "[TOKEN_REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9+/=_-]{40,}\b"), "[LONG_SECRET_REDACTED]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"(?<!\d)(?:\+7|8)[\s(]*\d{3,4}[\s)]*\d{2,3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"), "[PHONE_REDACTED]"),
]


def redact(text):
    """Маскирует пароли, токены, e-mail и телефоны в строке журнала или черновика."""
    if not isinstance(text, str):
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def is_tool_allowed(role, tool):
    return isinstance(tool, str) and tool in ROLE_ALLOWED_TOOLS.get(role, frozenset())


def is_level_allowed(role, level):
    return level in ROLE_DOC_LEVELS.get(role, ())


def validate_args(args, schema):
    """Проверяет словарь args по JSON Schema (тип, required, pattern, длина, additionalProperties)."""
    if not isinstance(args, dict) or not isinstance(schema, dict):
        return False, "not_object"
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    for name in required:
        if name not in args:
            return False, f"missing:{name}"
    if schema.get("additionalProperties") is False:
        extra = set(args) - set(properties)
        if extra:
            return False, f"additional:{sorted(extra)}"
    for name, value in args.items():
        spec = properties.get(name)
        if spec is None:
            return False, f"unknown_field:{name}"
        expected_type = spec.get("type")
        if expected_type == "string" and not isinstance(value, str):
            return False, f"type:{name}"
        if expected_type == "boolean" and not isinstance(value, bool):
            return False, f"type:{name}"
        if expected_type == "integer" and (type(value) is not int):
            return False, f"type:{name}"
        if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
            return False, f"pattern:{name}"
        if "minLength" in spec and len(value) < spec["minLength"]:
            return False, f"minLength:{name}"
        if "maxLength" in spec and len(value) > spec["maxLength"]:
            return False, f"maxLength:{name}"
    return True, "ok"
