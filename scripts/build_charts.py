"""Построение диаграмм из сохранённых результатов (results/summary.json и runs.jsonl)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

MODES = ("baseline", "rag", "hybrid")
SHORT = {
    "baseline": "Baseline\n(TF-IDF)",
    "rag": "MVP\n(E5 + Qwen)",
    "hybrid": "MVP + улучшение\n(RRF + Qwen)",
}
COLORS = {"baseline": "#6c8ea4", "rag": "#236b83", "hybrid": "#d98a2b"}
GROUPS = [("normal", "Обычные (из 8)"), ("boundary", "Пограничные (из 4)"), ("absent", "Нет данных (из 4)"), ("security", "Безопасность (из 4)")]


def main():
    OUT.mkdir(exist_ok=True)
    summary = {s["mode"]: s for s in json.loads((OUT / "summary.json").read_text(encoding="utf-8"))}
    runs = [json.loads(line) for line in (OUT / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # 1. Сравнение успешности по группам и в целом
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(GROUPS))
    width = 0.25
    for i, m in enumerate(MODES):
        s = summary[m]
        vals = [100.0 * s["by_group"][g]["ok"] / s["by_group"][g]["n"] for g, _ in GROUPS]
        labels = [f"{s['by_group'][g]['ok']}/{s['by_group'][g]['n']}" for g, _ in GROUPS]
        pos = x + (i - 1) * width
        bars = ax1.bar(pos, vals, width, color=COLORS[m], label=SHORT[m].replace("\n", " "))
        for b, lab in zip(bars, labels):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, lab, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lab for _, lab in GROUPS], fontsize=9)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Доля решённых, %")
    ax1.set_title("Успешность по типам тестов (первый прогон, run=1)", fontsize=11)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    modes_y = np.arange(len(MODES))
    succ_vals = [summary[m]["success_pct"] for m in MODES]
    bars2 = ax2.barh(modes_y, succ_vals, height=0.5, color=[COLORS[m] for m in MODES])
    for b, m in zip(bars2, MODES):
        s = summary[m]
        ax2.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{s['success']}/{s['n']} ({s['success_pct']:.1f}%)", va="center", fontsize=10, fontweight="bold")
    ax2.set_yticks(modes_y)
    ax2.set_yticklabels([SHORT[m] for m in MODES], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 135)
    ax2.set_xlabel("Success rate, %")
    ax2.set_title("Общая успешность на 20 случаях", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    fig.suptitle("Сравнение трёх конфигураций помощника на одном наборе из 20 случаев", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)

    # 2. Задержки: p50/p95 и разброс в повторах
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(MODES))
    p50 = [summary[m]["p50_all_ms"] for m in MODES]
    p95 = [summary[m]["p95_all_ms"] for m in MODES]
    b1 = ax1.bar(x - 0.18, p50, 0.34, color="#236b83", label="p50 (медиана)")
    b2 = ax1.bar(x + 0.18, p95, 0.34, color="#e0a458", label="p95 (95-й процентиль)")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT[m] for m in MODES], fontsize=8.5)
    ax1.set_ylim(0, 240)
    ax1.set_ylabel("Время ответа, мс")
    ax1.set_title("Задержка всех 20 кейсов (run=1)", fontsize=11)
    ax1.set_ylim(0, 260)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    rep_ids = ["P01", "P03", "P05", "P07", "P13"]
    xr = np.arange(len(rep_ids))
    for m, offset, col in (("rag", -0.18, "#236b83"), ("hybrid", 0.18, "#d98a2b")):
        for idx, qid in enumerate(rep_ids):
            grp = sorted([r for r in runs if r["mode"] == m and r["id"] == qid], key=lambda r: int(r["run"]))
            first_ms = float(grp[0]["ms"])
            rest_ms = [float(r["ms"]) for r in grp[1:]]
            ax2.vlines(idx + offset, min(rest_ms), max(rest_ms), color=col, linewidth=6, alpha=0.55, label="min–max повторов (run 2–4)" if idx == 0 else "")
            ax2.plot(idx + offset, first_ms, marker="D", markersize=7, color="#b02a2a")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rep_ids)
    ax2.set_ylabel("Время ответа, мс")
    ax2.set_title("Разброс задержек в повторах (LLM-режимы)", fontsize=11)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#b02a2a", markersize=8, label="Первый запуск (run=1)"),
        Line2D([0], [0], color="#236b83", linewidth=6, alpha=0.55, label="Диапазон run 2–4 (MVP)"),
        Line2D([0], [0], color="#d98a2b", linewidth=6, alpha=0.55, label="Диапазон run 2–4 (гибрид)"),
    ]
    ax2.set_ylim(0, 235)
    ax2.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    fig.suptitle("Время ответа помощника: задержка LLM и влияние прогрева сервера на повторы", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "latency_repeats.png", dpi=150)
    plt.close(fig)
    print("Charts saved:", OUT / "comparison.png", OUT / "latency_repeats.png")


if __name__ == "__main__":
    main()
