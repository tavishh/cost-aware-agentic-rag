"""Exploratory cross-fitted comparison within ONE split (ddev): FQI vs FQI+grounding.

Protocol (agreed with Role 3):
  * 5 folds by question (every node of a question in the same fold), identical for both
    versions and for the correctness check in rl.grounding (same make_folds, same seed);
  * for each fold: the scaler and FQI are fitted on the other 4 folds only, then both
    versions are evaluated on the held-out fold;
  * settings are fixed in advance (no tuning on held-out folds): FQI epochs, network size,
    seeds, and the list of (lambda, cost scale) settings below;
  * FQI+g sees 17 + 3 grounding features and pays c_ver per verified node;
  * results are paired out-of-fold per question; FQI+g - FQI with a paired bootstrap CI.
These are exploratory ddev results, not test-set performance.

Usage (from the repo root):
  python3 -m rl.crossfit --tree <ddev tree> --scores <ddev scores> --out outputs/rl/crossfit_ddev
"""
import argparse
import csv
from types import SimpleNamespace

import torch

from rl import baselines as B
from rl.env import TreeEnv, action_mask
from rl.features import Scaler, node_features
from rl.fqi import chooser, fqi
from rl.grounding import grounding_features, load_scores, make_folds
from rl.tree_data import load_trees

SETTINGS = [(0.25, 1.0), (1.0, 1.0), (0.25, 0.0), (0.25, 4.0)]   # (lambda, cost scale), fixed


def tensors(ids, raw, scaler, masks):
    X = torch.tensor([scaler.transform(raw[i]) for i in ids], dtype=torch.float32)
    return {i: k for k, i in enumerate(ids)}, X, masks


def run(args):
    nodes, roots = load_trees(args.tree)
    g = load_scores(args.scores, nodes)
    # The verifier executes (and is charged) only on ok / invalid_claim nodes:
    # roots (no_evidence) and empty answers do no verifier work.
    ver_nodes = {n for n, r in g.items() if r["status"] in ("ok", "invalid_claim")}
    fold_of = make_folds(roots, args.folds, args.fold_seed)
    ids = list(nodes)
    raw = {"FQI": {i: node_features(nodes, i) for i in ids}}
    raw["FQI+g"] = {i: raw["FQI"][i] + grounding_features(g, i) for i in ids}
    masks = torch.tensor([action_mask(nodes, i) for i in ids], dtype=torch.bool)
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []

    for lam, scale in SETTINGS:
        base = dict(lam=lam, c_ret=args.c_ret * scale, c_llm=args.c_llm * scale)
        costs = {"FQI": base, "FQI+g": dict(base, c_ver=args.c_ver * scale, ver_nodes=ver_nodes)}
        oof = {"FQI": {}, "FQI+g": {}}                       # qid -> seed-averaged result
        for k in range(args.folds):
            train = {q: r for q, r in roots.items() if fold_of[q] != k}
            held = {q: r for q, r in roots.items() if fold_of[q] == k}
            for name in ("FQI", "FQI+g"):
                # Preprocessing fitted on the training folds only.
                scaler = Scaler().fit([raw[name][i] for i in ids if nodes[i]["qid"] in train])
                idx, X, M = tensors(ids, raw[name], scaler, masks)
                env = TreeEnv(nodes, held, **costs[name])
                per_seed = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    hp = SimpleNamespace(hidden=64, lr=1e-3, wd=1e-4, epochs=args.epochs,
                                         **costs[name])
                    nets = fqi(nodes, train, idx, X, M, hp)
                    per_seed.append(B.play(env, chooser(nets, nodes, idx, X, M)))
                for j, q in enumerate(held):               # play() follows env.roots order
                    oof[name][q] = tuple(sum(r[j][c] for r in per_seed) / len(per_seed)
                                         for c in range(len(per_seed[0][0])))
            print(f"  lambda={lam} cost x{scale:g}: fold {k + 1}/{args.folds} done", flush=True)

        order = sorted(oof["FQI"])
        a = [oof["FQI"][q] for q in order]
        b = [oof["FQI+g"][q] for q in order]
        d, lo, hi = B.paired_ci(b, a)
        print(f"\nlambda={lam}, cost x{scale:g}  ({len(order)} questions, out-of-fold, "
              f"{len(seeds)} seeds)")
        for name, res in (("FQI", a), ("FQI+g", b)):
            s = B.summary(res)
            print(f"  {name:6s} reward {s['reward']:+.3f}  InAcc {s['InAcc']:.3f}  halluc "
                  f"{s['halluc']:.3f}  abstain {s['abstain']:.3f}  sel.acc {s['sel_acc']:.3f}  "
                  f"RC {s['RC']:.2f}  LMC {s['LMC']:.2f}")
            rows.append({"lam": lam, "cost_scale": scale, "group": name, **s})
        print(f"  FQI+g - FQI: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  (FQI+g pays c_ver="
              f"{args.c_ver * scale:g} per visited node where the verifier ran)")
        rows.append({"lam": lam, "cost_scale": scale, "group": "FQI+g - FQI",
                     "reward": d, "ci_lo": lo, "ci_hi": hi})

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("lam", "cost_scale", "group"), k))
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("\nsaved:", args.out + ".csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold_seed", type=int, default=0)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=100)      # fixed in advance
    p.add_argument("--c_ret", type=float, default=0.05)
    p.add_argument("--c_llm", type=float, default=0.02)
    p.add_argument("--c_ver", type=float, default=0.01)
    run(p.parse_args())
