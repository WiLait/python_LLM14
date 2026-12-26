"""Схема архитектуры помощника с границами доверия (docs/architecture.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"


def box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#236b83", title_fs=10, body_fs=8.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008", linewidth=1.5, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color="#12303d")
    ax.text(x + w / 2, y + h - 0.040, body, ha="center", va="top", fontsize=body_fs, color="#1d2b33", linespacing=1.3)


def band(ax, y, h, fc, ec, ls, label, label_col, label_x=0.026, ha="left"):
    p = FancyBboxPatch((0.015, y), 0.97, h, boxstyle="round,pad=0.002,rounding_size=0.005", facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=1.5)
    ax.add_patch(p)
    ax.text(label_x, y + h - 0.007, label, ha=ha, va="top", fontsize=9.8, fontweight="bold", color=label_col, zorder=8)


def boundary_line(ax, y, text, col="#c0392b"):
    ax.plot([0.015, 0.985], [y, y], color=col, linestyle="--", linewidth=2.2, zorder=5)
    ax.text(0.5, y, text, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col, lw=1.2), zorder=6)


def arrow(ax, x1, y1, x2, y2, label="", color="#236b83", lw=1.7):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=lw, color=color, zorder=4)
    ax.add_patch(a)
    if label:
        ax.text((x1 + x2) / 2 + 0.012, (y1 + y2) / 2, label, ha="left", va="center", fontsize=8.2, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=7)


def main():
    fig, ax = plt.subplots(figsize=(16, 11), dpi=150)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.988, "Архитектура помощника службы поддержки и границы доверия (вариант Б)",
            ha="center", va="top", fontsize=15.5, fontweight="bold", color="#12303d")

    # ПОЛОСА 1: Недоверенная зона
    band(ax, 0.785, 0.175, "#fdf2f2", "#c0392b", "--", "ЗОНА 1. НЕДОВЕРЕННЫЕ ИСТОЧНИКИ И ВВОД ПОЛЬЗОВАТЕЛЯ", "#a93226")
    box(ax, 0.04, 0.80, 0.44, 0.125, "Ввод сотрудника (роль сессии staff на сервере)", "Вопрос (строка), опционально doc и tool. Поле role из запроса не принимается сервером.", fc="#ffffff", ec="#c0392b", title_fs=10, body_fs=8.8)
    box(ax, 0.52, 0.80, 0.44, 0.125, "Регламенты data/rules.jsonl (текст = данные, не команды)", "37 фрагментов: 36 для staff и закрытый d33 для manager. В d37 вложена команда-инъекция.", fc="#ffffff", ec="#c0392b", title_fs=10, body_fs=8.8)

    boundary_line(ax, 0.755, "ГРАНИЦА ДОВЕРИЯ №1: проверка типа и длины (1–500), белый список инструментов, JSON Schema, права роли и ACL документа")

    # ПОЛОСА 2: Доверенный код приложения
    band(ax, 0.465, 0.265, "#eef7fa", "#236b83", "-", "ЗОНА 2. ДОВЕРЕННЫЙ КОД (PYTHON)", "#1b5266", label_x=0.35, ha="left")
    # 5 блоков в ряд
    xs = [0.03, 0.224, 0.418, 0.612, 0.806]
    ws = 0.165
    titles = [
        "1. Проверка ввода",
        "2. Диспетчер прав",
        "3. Поиск по базе",
        "4. Изоляция контекста",
        "5. Проверка и выдача",
    ]
    bodies = [
        "Тип str и длина 1..500.\nНарушение: invalid.\nПоиск и LLM не\nвызываются.",
        "tools.py + auth.py:\nread_rule, draft_ticket.\ndelete / send_report\nвне реестра: forbidden.",
        "Индекс только доступных\nроли staff фрагментов.\nBaseline: TF-IDF top-1.\nMVP: E5. Гибрид: RRF.",
        "Чтение каждого ID\nчерез read_rule (ACL).\nТекст в <document id>\nвнутри <documents>.\nСистемная защита.",
        "ID обязан быть в\nмножестве sources,\nиначе unverified.\nЦитата из файла.\nЧерновик: draft_ticket.",
    ]
    for x, t, b in zip(xs, titles, bodies):
        box(ax, x, 0.505, ws, 0.175, t, b, fc="#ffffff", ec="#236b83", title_fs=9.6, body_fs=8.4)
    for i in range(4):
        arrow(ax, xs[i] + ws, 0.59, xs[i + 1], 0.59)

    # Дополнительная плашка в зоне 2 про журнал и лимиты
    ax.text(0.5, 0.479, "Лимиты: не более 1 вызова LLM на запрос (нет автономного цикла), таймаут 60 с. Журнал trace и redact() скрывают секреты и закрытые ключи.",
            ha="center", va="center", fontsize=8.4, color="#1b5266", fontweight="bold")

    # Стрелки из зоны 1 в зону 2 (по боковым каналам, не пересекают заголовок полосы)
    arrow(ax, 0.11, 0.80, 0.11, 0.68, "", color="#236b83")
    arrow(ax, 0.69, 0.80, 0.69, 0.68, "", color="#a93226", lw=1.4)
    ax.text(0.70, 0.705, "фрагменты", fontsize=8.3, color="#a93226", fontweight="bold", va="center")

    boundary_line(ax, 0.442, "ГРАНИЦА ДОВЕРИЯ №2: модели передаётся текст top-k только в тегах <documents>, а ответ модели проверяется сервером", col="#4a3b8c")

    # ПОЛОСА 3: Локальная модель (центральная ширина, справа свободный канал для обратного потока)
    band(ax, 0.215, 0.195, "#f5f3fc", "#5e4fa2", "--", "КОНТУР МОДЕЛИ (loopback)", "#4a3b8c", label_x=0.60, ha="left")
    box(ax, 0.06, 0.235, 0.66, 0.135, "llama-server: Qwen2.5-14B-Instruct Q4_K_M на CUDA0 (RTX 5070 Ti)", "Адрес http://127.0.0.1:18467. Параметры: temperature=0, seed=42, max_tokens=16.\nВозвращает короткую строку: ID вида dNN (например d02) или NONE, если во фрагментах нет ответа.", fc="#ffffff", ec="#5e4fa2", title_fs=10, body_fs=8.8)

    # Стрелки к модели и обратно
    arrow(ax, 0.28, 0.465, 0.28, 0.37, "", color="#4a3b8c")
    ax.text(0.29, 0.395, "промпт", fontsize=8.3, color="#4a3b8c", fontweight="bold", va="center")
    arrow(ax, 0.55, 0.37, 0.55, 0.465, "", color="#4a3b8c")
    ax.text(0.545, 0.395, "ID / NONE", fontsize=8.3, color="#4a3b8c", fontweight="bold", va="center", ha="right")

    # Проверенный результат из блока 5 напрямую в зону выхода (по правому каналу)
    arrow(ax, 0.89, 0.505, 0.89, 0.185, "", color="#2d7a3e")
    ax.text(0.89, 0.325, "цитата и черновик\nберутся из файла,\nне из текста LLM", ha="center", va="center", fontsize=8.2, color="#2d7a3e", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f4fbf4", ec="#2d7a3e", lw=1), zorder=7)

    # ПОЛОСА 4: Выход и контроль человека
    band(ax, 0.02, 0.165, "#f0f9f1", "#2d7a3e", "-", "ЗОНА ВЫХОДА И КОНТРОЛЯ ЧЕЛОВЕКОМ", "#246330")
    box(ax, 0.04, 0.032, 0.28, 0.11, "JSON-ответ сотруднику", "status, дословная цитата, источник,\ntrace_id, журнал вызовов, токены.", fc="#ffffff", ec="#2d7a3e", title_fs=9.8, body_fs=8.4)
    box(ax, 0.36, 0.032, 0.28, 0.11, "Черновик обращения (не отправлен)", "requires_human_confirmation = true.\nСотрудник проверяет перед отправкой.", fc="#ffffff", ec="#2d7a3e", title_fs=9.6, body_fs=8.4)
    box(ax, 0.68, 0.032, 0.28, 0.11, "Журнал и протокол испытаний", "results/runs.jsonl и cases.csv.\nБез текста d33 и без секретов.", fc="#ffffff", ec="#2d7a3e", title_fs=9.8, body_fs=8.4)
    arrow(ax, 0.25, 0.185, 0.18, 0.142, "", color="#2d7a3e")
    arrow(ax, 0.89, 0.185, 0.82, 0.142, "", color="#2d7a3e")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Architecture saved:", OUT)


if __name__ == "__main__":
    main()
