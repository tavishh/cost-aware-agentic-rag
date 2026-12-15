"""Baseline evaluation harness (Role 2- Debbie).

Run from the repo root (paths are relative to outputs/tree/):
    python3 eval/harness.py
Strict InAcc is the main metric; substring InAcc is shown in brackets.
tokens(in+out) = average input + output tokens per question.
The oracle here is an accuracy oracle (any path correct), not the RL reward oracle.
"""

import json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.env import inacc      # Tavish's matcher: inacc(pred, golds, strict=True)

D = "outputs/tree/"
M = "Llama-3.1-8B-Instruct_accumulate.jsonl"
FILES = {
    "bm25": {"dev": D + "nq_ddev_dpr_tree15_" + M, "test": D + "nq_arag_test_tree15_" + M},
    "e5":   {"dev": D + "nq_ddev_dpr_e5_tree15_" + M, "test": D + "nq_arag_test_e5_tree15_" + M},
}

def load(fn):
    by_path = defaultdict(dict)                      # path -> {qid: node}
    for line in open(fn):
        n = json.loads(line)
        n["_strict"] = 1 if inacc(n["answer_call"]["text"], n["gold"], strict=True) else 0
        path = n["node_id"][len(n["qid"]):].lstrip("/") or "root"
        by_path[path][n["qid"]] = n
    return by_path

def val(n, which):
    return n["_strict"] if which == "strict" else n["metrics"]["inacc"]   # stored = substring

def score(bp, path):
    nodes = list(bp[path].values())
    k = len(nodes)
    return {"strict": sum(n["_strict"] for n in nodes) / k,
            "sub": sum(n["metrics"]["inacc"] for n in nodes) / k,
            "tokens": sum(n["cum_cost"]["tokens_in"] + n["cum_cost"]["tokens_out"] for n in nodes) / k,
            "tin": sum(n["cum_cost"]["tokens_in"] for n in nodes) / k,
            "n": k}

def oracle(bp, paths, which):
    qids = list(bp["root"])
    return sum(max(val(bp[p][q], which) for p in paths if q in bp[p]) for q in qids) / len(qids)

def best_fixed(dev):
    # agreed rule: all 1-, 2- and 3-step paths, best strict InAcc on ddev, ties -> fewer avg input tokens
    cands = [p for p in dev if p != "root"]
    sc = {p: score(dev, p) for p in cands}
    return min(cands, key=lambda p: (-sc[p]["strict"], sc[p]["tin"])), sc

def show(label, s):
    print(f"  {label:36} strict={s['strict']:.3f} (sub {s['sub']:.3f})  tokens(in+out)={s['tokens']:6.0f}  n={s['n']}")

for name, f in FILES.items():
    dev, test = load(f["dev"]), load(f["test"])
    print(f"\n=== retriever: {name} ===")
    for split, bp in (("dev", dev), ("test", test)):
        print(f"[{split}]")
        show("never retrieve (root)", score(bp, "root"))
        show("retrieve once (R)", score(bp, "R"))
        show("retrieve 3 times (R/R/R)", score(bp, "R/R/R"))

    best, dev_sc = best_fixed(dev)
    print(f"[dev] best fixed path: {best}  strict={dev_sc[best]['strict']:.3f}")
    show(f"[test] best fixed path ({best})", score(test, best))

    ret_only = ["root", "R", "R/R", "R/R/R"]
    for which in ("strict", "sub"):
        print(f"[test] accuracy oracle ({which}), all paths: {oracle(test, list(test), which):.3f}   "
              f"retrieve only: {oracle(test, ret_only, which):.3f}")