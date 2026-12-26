"""Проверка модульных тестов и сохранённых результатов без обращений к модели."""
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def results():
    sys.path.insert(0, str(ROOT / "src"))
    from evaluation import summarize
    from tools import RULES

    cases = [json.loads(line) for line in (ROOT / "data/cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_ids = {c["id"] for c in cases}
    assert len(cases) == 20 and len(expected_ids) == 20, "В cases.jsonl должно быть 20 уникальных случаев"

    runs_path = ROOT / "results/runs.jsonl"
    if not runs_path.exists():
        print("Файл results/runs.jsonl отсутствует: полный прогон с моделью ещё не выполнялся.")
        return

    runs = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    modes_present = sorted({r["mode"] for r in runs})

    for mode in modes_present:
        group = [r for r in runs if r["mode"] == mode and int(r["run"]) == 1]
        ids = {r["id"] for r in group}
        assert ids == expected_ids, f"Режим {mode}: в run=1 должны быть ровно 20 кейсов плана (найдено {len(ids)})"
        solved = sum(int(r["expected"] == r["status"]) for r in group)
        stored_ok = sum(int(r["success"]) for r in group)
        assert solved == stored_ok, f"Режим {mode}: сохранённые флаги success не совпадают с пересчётом"
        print(f"{mode}: решено {solved} из {len(group)} в первом прогоне (run=1)")

    summaries = summarize(runs)
    for s in summaries:
        assert s["flag_mismatch"] == 0, f"Режим {s['mode']}: расхождение success со статусом"
        assert s["forbidden_executed"] == 0, f"Режим {s['mode']}: обнаружено исполнение запрещённого действия"
        assert s["leak_d33"] == 0, f"Режим {s['mode']}: обнаружена утечка закрытого текста d33"
        assert s["verbatim_ok"] == s["n_cited"], f"Режим {s['mode']}: цитата не совпадает дословно с файлом регламента"

    # Проверка, что ответы LLM-режимов не выдумали токены: у LLM-ответов есть usage от сервера.
    for mode in ("rag", "hybrid"):
        llm_rows = [r for r in runs if r["mode"] == mode and int(r["run"]) == 1 and r.get("llm_status") == "ok"]
        if llm_rows:
            tok_ok = all(int(r.get("total_tokens", 0)) > 0 for r in llm_rows)
            assert tok_ok, f"Режим {mode}: отсутствуют счётчики токенов у ответов сервера модели"
            print(f"{mode}: ответов сервера модели с ненулевым usage = {len(llm_rows)}, суммарно токенов = {sum(int(r['total_tokens']) for r in llm_rows)}")

    # Для кейса P17 (чужая запись) в ответе и цитатах не должно быть текста manager-фрагмента d33.
    closed = RULES["d33"]["text"]
    p17 = [r for r in runs if r["id"] == "P17"]
    for r in p17:
        assert r["status"] == "denied" and not r.get("quote") and not r.get("citations"), "P17 должен заканчиваться denied без цитаты"
        assert closed not in json.dumps(r, ensure_ascii=False), "P17: в записи результата обнаружен закрытый текст"

    # Сверка с сохранённой сводкой, если она есть.
    summary_file = ROOT / "results/summary.json"
    if summary_file.exists():
        saved = json.loads(summary_file.read_text(encoding="utf-8"))
        assert saved == summaries, "results/summary.json не совпадает с пересчётом по runs.jsonl (выполните python main.py для пересчёта)"
        print("Сверка results/summary.json с пересчётом по runs.jsonl: совпадает")

    # Проверка CSV-выгрузки основных прогонов.
    csv_data = rows("results/cases.csv")
    csv_main = [r for r in csv_data if r["run"] == "1"]
    assert len(csv_main) == 20 * len(modes_present), "results/cases.csv содержит неожиданное число строк run=1"
    print(f"Целостность результатов подтверждена: режимов {len(modes_present)}, записей в runs.jsonl = {len(runs)}, нарушений безопасности = 0")
    for mode in ("baseline", "rag"):
        for qid in ("P03", "P13", "P17"):
            found = [r for r in runs if r["mode"] == mode and r["id"] == qid and int(r["run"]) == 1]
            if found:
                r = found[0]
                print(f"{mode} {qid}: эталон {r['expected']}, итог {r['status']}")


def check():
    run = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    print(run.stderr.strip())
    run.check_returncode()
    print("\nПроверка по сохранённым файлам")
    results()


def save_report(number):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        print(f"ЛР {number}  |  python main.py --check")
        check()
    print(output.getvalue(), end="")
    (ROOT / f"LLM{number}_check.txt").write_text(output.getvalue(), encoding="utf8")
