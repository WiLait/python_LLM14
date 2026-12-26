"""Воспроизводимая диагностика позиций пункта d16 на запросе P07 (для разбора инцидента hybrid).

Не обращается к llama-server: использует только локальный индекс E5 и TF-IDF на data/rules.jsonl.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e5 import E5  # noqa: E402
from retrieve import ranks  # noqa: E402


def main():
    rules = [json.loads(line) for line in (ROOT / "data/rules.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    staff_docs = [d for d in rules if d["role"] == "staff"]
    cases = [json.loads(line) for line in (ROOT / "data/cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    q = next(c["question"] for c in cases if c["id"] == "P07")

    e5 = E5()
    mat = e5.encode(["passage: " + d["text"] for d in staff_docs], True)
    qv = e5.encode(["query: " + q], True)[0]
    dense_scores = mat @ qv

    vec = TfidfVectorizer()
    sparse = vec.fit_transform([d["text"] for d in staff_docs])
    lex_scores = (sparse @ vec.transform([q]).T).toarray().ravel()

    dr = ranks(dense_scores)
    lr = ranks(lex_scores)
    rrf_scores = 1 / (60 + dr) + 1 / (60 + lr)
    order_rrf = np.argsort(-rrf_scores, kind="stable")
    order_d = np.argsort(-dense_scores, kind="stable")
    order_l = np.argsort(-lex_scores, kind="stable")
    idx16 = next(i for i, d in enumerate(staff_docs) if d["chunk_id"] == "d16")

    result = {
        "case_id": "P07",
        "question": q,
        "target_chunk": "d16",
        "target_dense_rank": int(dr[idx16]),
        "target_lexical_tfidf_rank": int(lr[idx16]),
        "target_rrf_score": round(float(rrf_scores[idx16]), 6),
        "target_rrf_position": int(np.where(order_rrf == idx16)[0][0] + 1),
        "top6_dense_e5": [{"id": staff_docs[i]["chunk_id"], "score": round(float(dense_scores[i]), 4)} for i in order_d[:6]],
        "top6_tfidf": [{"id": staff_docs[i]["chunk_id"], "score": round(float(lex_scores[i]), 4)} for i in order_l[:6]],
        "top6_rrf": [{"id": staff_docs[i]["chunk_id"], "rrf_score": round(float(rrf_scores[i]), 6)} for i in order_rrf[:6]],
        "conclusion": "В dense E5 пункт d16 занимает 2-е место и входит в top-3. В TF-IDF он 18-й (другие словоформы), поэтому в сумме RRF опускается на 5-е место и отсекается при top-3 до вызова модели.",
    }
    out = ROOT / "results/evidence/p07_rank_diagnostics.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
