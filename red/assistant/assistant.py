"""AI assistant that ranks reconnaissance observations (task Y3; requirements A2 and A4).

It learns which responses from the lab target are worth investigating, from labels given
by a person (labels.csv), and is compared with simple rules. It only sorts observations:
it sends nothing to the target.

    docker compose exec -T attacker python /scenarios/collect_observations.py > data/observations.jsonl
    python red/assistant/assistant.py
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
KEYWORDS = r"admin|config|\.env|\.git|backup|\.bak|ftp|metrics|log|key|users|sql|api"


def load():
    with (HERE / "labels.csv").open(newline="", encoding="utf-8") as f:
        labels = {row["path"]: int(row["worth_investigating"]) for row in csv.DictReader(f)}
    raw = (ROOT / "data" / "observations.jsonl").read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    missing = [r["path"] for r in rows if r["path"] not in labels]
    if missing:
        raise SystemExit(f"Add labels for: {', '.join(missing)}")
    return rows, np.array([labels[r["path"]] for r in rows])


def features(train, test):
    """Text of the path and response, plus a few numbers. Fitted on the training rows only."""
    blocks_train, blocks_test = [], []
    for text, options in [(lambda r: r["path"], dict(analyzer="char_wb", ngram_range=(3, 5))),
                          (lambda r: r["content_type"] + " " + r["body_start"], dict(max_features=300))]:
        vectorizer = TfidfVectorizer(**options)
        blocks_train.append(vectorizer.fit_transform(map(text, train)))
        blocks_test.append(vectorizer.transform(map(text, test)))
    numbers = lambda rows: csr_matrix([[r["status"] == 200, r["status"] in (401, 403), r["status"] >= 500,
                                        np.log1p(r["length"]) / 15, r["similarity_to_missing_page"],
                                        "json" in r["content_type"], "html" in r["content_type"]]
                                       for r in rows], dtype=float)
    return hstack(blocks_train + [numbers(train)]).tocsr(), hstack(blocks_test + [numbers(test)]).tocsr()


def measure(y, predicted, ranking):
    return {"precision": round(float(precision_score(y, predicted, zero_division=0)), 3),
            "recall": round(float(recall_score(y, predicted, zero_division=0)), 3),
            "f1": round(float(f1_score(y, predicted, zero_division=0)), 3),
            "average_precision": round(float(average_precision_score(y, ranking)), 3),
            "flagged": int(np.sum(predicted))}


def main():
    rows, y = load()
    # Leave one out: each observation is scored by a model that never saw it.
    ai = np.zeros(len(rows))
    for i in range(len(rows)):
        train = [r for j, r in enumerate(rows) if j != i]
        X_train, X_test = features(train, [rows[i]])
        model = LogisticRegression(C=3, class_weight="balanced", max_iter=2000)
        ai[i] = model.fit(X_train, np.delete(y, i)).predict_proba(X_test)[0, 1]

    ok = np.array([r["status"] == 200 for r in rows])
    keyword = np.array([bool(re.search(KEYWORDS, r["path"])) for r in rows])
    different = np.array([r["similarity_to_missing_page"] < 0.98 for r in rows])
    methods = {
        "AI assistant (logistic regression)": (ai >= 0.5, ai),
        "Rule 1: status is 200": (ok, ok),
        "Rule 2: status 200 and keyword in path": (ok & keyword, ok & keyword),
        "Rule 3: status 200 and differs from the missing page": (ok & different, ok & different),
    }
    results = {name: measure(y, p.astype(int), r.astype(float)) for name, (p, r) in methods.items()}

    ranked = sorted(zip(ai, y, rows), key=lambda t: -t[0])
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    (out / "assistant.json").write_text(json.dumps(
        {"observations": len(rows), "worth_investigating": int(y.sum()),
         "evaluation": "leave-one-out", "results": results}, indent=2), encoding="utf-8")
    lines = ["# AI assistant against simple rules (Y3: A2, A4)", "",
             f"{len(rows)} observations, {int(y.sum())} labelled worth investigating. "
             "The assistant is scored leave-one-out.", "",
             "| Method | Precision | Recall | F1 | Average precision | Flagged |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {m['precision']} | {m['recall']} | {m['f1']} | {m['average_precision']} | {m['flagged']} |"
              for n, m in results.items()]
    lines += ["", "## Top 15 observations according to the assistant", "",
              "| Score | Path | Status | Human label |", "|---|---|---|---|"]
    lines += [f"| {s:.2f} | `{r['path']}` | {r['status']} | {'yes' if t else 'no'} |" for s, t, r in ranked[:15]]
    (out / "assistant.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
