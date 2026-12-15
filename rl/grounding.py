"""Grounding-score features (from Arja's verifier) and a usefulness check.

Score files: one JSONL row per node, keyed by node_id, as written by
`verifier.score_nodes` (fields used: node_id, status, grounding_score, has_evidence).
Scores must be computed without gold answers; this module never reads gold either,
except to build correctness labels for the offline check below.

Usefulness check on one split (e.g. BM25 ddev), from the repo root:
    python3 -m rl.grounding --tree <ddev tree> --scores <ddev scores>

It reports (1) the AUC of the grounding score alone for predicting whether a draft is
correct, and (2) whether adding it to the 17 existing features improves a simple
logistic-regression correctness predictor, using 5-fold cross-validation grouped by
question (so no question appears in both training and evaluation folds).
"""
import argparse
import hashlib
import json
import math
import random

GROUNDING_FEATURE_NAMES = ["grounding_score", "grounding_available", "grounding_has_evidence"]
USABLE = {"ok", "no_evidence", "empty_answer", "invalid_claim"}


def fingerprint(value):
    """Same as verifier.score_nodes.fingerprint (answer_hash / input_hash)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_scores(path, nodes, require_all=True):
    """{node_id: row}, combining verifier.integration.load_scores' strict checks
    (schema, stale answer, wrong context, mixed configs, duplicates, unknown or missing
    nodes) with support for invalid_claim rows (null score = unavailable, not low)."""
    scores, config = {}, None
    for line in open(path):
        if not line.strip():
            continue
        row = json.loads(line)
        nid = row["node_id"]
        if nid in scores:
            raise ValueError(f"duplicate score for {nid}")
        if nid not in nodes:
            raise ValueError(f"score for unknown node {nid} (wrong split or retriever?)")
        if row.get("schema_version") != 1:
            raise ValueError(f"unsupported verifier schema for {nid}")
        if row.get("answer_hash") != fingerprint(nodes[nid]["answer_call"]["text"]):
            raise ValueError(f"stale answer score for {nid}")
        if "context_docids" in nodes[nid] and row.get("context_docids") != nodes[nid]["context_docids"]:
            raise ValueError(f"wrong retriever/context for {nid}")
        if config is not None and row.get("verifier") != config:
            raise ValueError(f"mixed verifier configurations (at {nid})")
        config = row.get("verifier")
        status, value = row.get("status"), row.get("grounding_score")
        if status not in USABLE:
            raise ValueError(f"unusable verifier status for {nid}: {status}")
        if status in ("empty_answer", "invalid_claim"):
            if value is not None:
                raise ValueError(f"{status} must have a null score ({nid})")
            if status == "invalid_claim" and not row.get("claim_issues"):
                raise ValueError(f"invalid_claim without claim_issues ({nid})")
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"grounding score out of range for {nid}: {value}")
        if not isinstance(row.get("has_evidence"), bool):
            raise ValueError(f"has_evidence must be boolean ({nid})")
        if status == "no_evidence" and (value != 0 or row["has_evidence"]):
            raise ValueError(f"inconsistent no_evidence row ({nid})")
        scores[nid] = row
    if require_all and set(nodes) - set(scores):
        raise ValueError(f"missing scores for {len(set(nodes) - set(scores))} nodes")
    return scores


def grounding_features(scores, node_id):
    """[score (0 if unavailable), available (0/1), has_evidence (0/1)]."""
    row = scores.get(node_id)
    if row is None:
        return [0.0, 0.0, 0.0]
    value = row.get("grounding_score")
    return [float(value) if value is not None else 0.0,
            float(value is not None), float(bool(row.get("has_evidence")))]


# ---------------- usefulness check ----------------

def make_folds(roots, folds=5, seed=0):
    """{qid: fold}: question-level folds, identical wherever the same seed is used."""
    qids = sorted(roots)
    random.Random(seed).shuffle(qids)
    return {q: k % folds for k, q in enumerate(qids)}


def _fit_logreg(X, y, l2=1e-3, steps=300, lr=0.5):
    import numpy as np
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def _auc(scores, labels):
    from rl.features import auc
    return auc(list(scores), list(labels))


def check(tree_path, scores_path, folds=5, seed=0):
    import numpy as np
    from rl.env import inacc
    from rl.features import node_features
    from rl.tree_data import load_trees

    nodes, roots = load_trees(tree_path)
    scores = load_scores(scores_path, nodes)
    ids = list(nodes)
    y = np.array([inacc(nodes[i]["answer_call"]["text"], nodes[roots[nodes[i]["qid"]]]["gold"])
                  for i in ids], dtype=float)
    base = np.array([node_features(nodes, i) for i in ids], dtype=float)
    extra = np.array([grounding_features(scores, i) for i in ids], dtype=float)
    status = [scores[i].get("status") for i in ids]
    print(f"nodes: {len(ids)}  correct drafts: {y.mean():.3f}  statuses: "
          + ", ".join(f"{s}={status.count(s)}" for s in sorted(set(status))))

    # (1) The score alone, on nodes that have evidence and a score (roots have none).
    m = (extra[:, 1] == 1) & (extra[:, 2] == 1)
    print(f"\n(1) grounding score alone, {int(m.sum())} nodes with evidence: "
          f"AUC {_auc(extra[m, 0], y[m]):.3f}  (0.5 = no signal)")
    for d in (1, 2, 3):
        md = m & np.array([nodes[i]["step"] == d for i in ids])
        if md.sum() and 0 < y[md].mean() < 1:
            print(f"    depth {d}: AUC {_auc(extra[md, 0], y[md]):.3f}  ({int(md.sum())} nodes)")

    # (2) Added value beyond the 17 features: grouped CV by question.
    fold_of = make_folds(roots, folds, seed)
    fold = np.array([fold_of[nodes[i]["qid"]] for i in ids])
    res = {"17 features": [], "17 + grounding": []}
    for k in range(folds):
        tr, te = fold != k, fold == k
        for name, X in (("17 features", base), ("17 + grounding", np.hstack([base, extra]))):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            w, b = _fit_logreg((X[tr] - mu) / sd, y[tr])
            p = ((X[te] - mu) / sd) @ w + b
            res[name].append(_auc(p, y[te]))
    print(f"\n(2) predicting draft correctness, {folds}-fold CV grouped by question:")
    for name, v in res.items():
        print(f"    {name:16s} AUC {np.mean(v):.3f} ± {np.std(v):.3f}")
    gain = np.array(res["17 + grounding"]) - np.array(res["17 features"])
    print(f"    gain from grounding: {gain.mean():+.3f} (per fold: "
          + ", ".join(f"{g:+.3f}" for g in gain) + ")")
    print("\nA clear, consistent gain in (2) is the signal that the score is worth adding to FQI.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tree", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args()
    check(a.tree, a.scores, a.folds)
