"""Score every node of a tree with the frozen experimental candidate (verifier.experiment).

Thin wrapper: the scoring logic and row schema are verifier.experiment.run's, unchanged.
This wrapper only
  * converts tree nodes to the review-input format that run() expects
    (node_id, qid, depth, question, answer, passages in exact generator context order),
  * writes `no_evidence` rows for nodes without passages (roots) and `empty_answer`
    rows for empty drafts, in the score_nodes schema, without calling any model,
  * keeps `invalid_claim` rows exactly as run() writes them (null score = unavailable),
  * runs in resumable chunks, merges rows in tree order, and writes a run summary
    (status counts, NLI pair counts from `windows`, latency, wall time, commit, device).

Resume is strict: a finished chunk is reused only if its saved inputs equal the current
inputs, its rows cover exactly the chunk's nodes with matching input/answer hashes, and the
run settings (claim mode, QA2D revision, device, chunk size) equal those recorded in
<out>.work/run_config.json. Any mismatch stops the run; use a fresh --out instead.

Usage (from the repo root, on a GPU node):
  python -m verifier.score_tree --tree <ddev tree> --passages outputs/tree/passages_final.jsonl \
      --out outputs/verifier/bm25_ddev_candidate.jsonl --cache-dir <model cache> \
      --claim-mode guarded-v2 --revision <frozen QA2D revision> --device cuda

Validation against the review-packet scorer on identical inputs:
  python -m verifier.score_tree --tree <ddev tree> --passages ... --cache-dir ... \
      --claim-mode guarded-v2 --revision ... --validate-inputs <review_inputs.jsonl> \
      --out outputs/verifier/validate_wrapper.jsonl
"""
import argparse
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

from verifier.score_nodes import fingerprint, read_jsonl

ZERO_COST = {"verifier_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0}


def review_item(node, passages):
    """The exact input format run() expects (as built by verifier.audit.prepare).
    Context order and duplicates are preserved. Missing passage text is an error."""
    missing = [d for d in node["context_docids"] if d not in passages]
    if missing:
        raise KeyError(f"{node['node_id']}: passage text missing for {missing[:3]}")
    return {"node_id": node["node_id"], "qid": node["qid"], "depth": node["step"],
            "question": node["question"], "answer": node["answer_call"]["text"],
            "passages": [passages[d] for d in node["context_docids"]]}


def full_input(item):
    """Same fingerprinted input as run(), so input_hash values are comparable."""
    x = {k: item[k] for k in ("node_id", "qid", "question", "answer")}
    x["passages"] = [{"docid": p["docid"], "text":
                      f"Wikipedia Title: {p['title']}\n{p['text']}" if p.get("title") else p["text"]}
                     for p in item["passages"]]
    return x


def model_free_row(item, status):
    """no_evidence (score 0, has_evidence false) or empty_answer (score null); no model call."""
    return {"schema_version": 1, "node_id": item["node_id"], "qid": item["qid"],
            "input_hash": fingerprint(full_input(item)), "answer_hash": fingerprint(item["answer"]),
            "context_docids": [p["docid"] for p in item["passages"]],
            "has_evidence": bool(item["passages"]),
            "status": status, "grounding_score": 0.0 if status == "no_evidence" else None,
            "windows": 0, "nli_batches": 0, "qa2d_calls": 0,
            "cost": dict(ZERO_COST), "verifier": None}


LOAD_TIMES = []
RUN_KEYS = ("claim_mode", "revision", "device", "chunk")


def check_run_config(work, args):
    """Record the run settings once; refuse to resume under different settings."""
    cfg = {k: getattr(args, k) for k in RUN_KEYS}
    path = work / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != cfg:
            raise SystemExit(f"{work} was created with {old}, not {cfg}. Use a fresh --out.")
    elif any(work.glob("chunk_*")):
        raise SystemExit(f"{work} has chunks but no run_config.json (older run). Use a fresh --out.")
    else:
        path.write_text(json.dumps(cfg, sort_keys=True))


def check_chunk(inp, out, chunk, text):
    """A scored chunk must match the current inputs exactly; otherwise refuse to reuse it."""
    if not inp.exists() or inp.read_text() != text:
        raise ValueError(f"{out.name}: inputs changed since this chunk was scored. Use a fresh --out.")
    rows = {r["node_id"]: r for r in read_jsonl(out)}
    if set(rows) != {it["node_id"] for it in chunk}:
        raise ValueError(f"{out.name}: rows do not cover exactly this chunk's nodes")
    for it in chunk:
        r = rows[it["node_id"]]
        if (r.get("answer_hash") != fingerprint(it["answer"])
                or r.get("input_hash") != fingerprint(full_input(it))):
            raise ValueError(f"{out.name}: stale score for {it['node_id']}. Use a fresh --out.")


def run_candidate(items, out, args):
    """Call the frozen scorer (with the device plumbing patch) unchanged."""
    import verifier.experiment as E
    E.run(str(items), str(out), args.cache_dir, args.revision, args.claim_mode, device=args.device)
    LOAD_TIMES.append(E.LAST_LOAD_S)


def environment():
    info = {}
    try:
        import platform
        import torch
        info.update(python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def score_tree(args):
    work = Path(args.out).with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    passages = {p["docid"]: p for p in read_jsonl(args.passages)}
    nodes = list(read_jsonl(args.tree))
    if args.limit:
        nodes = nodes[:args.limit]
    items = [review_item(n, passages) for n in nodes]

    to_score = [it for it in items if it["passages"] and it["answer"].strip()]
    check_run_config(work, args)
    start = time.time()
    expected = []
    for c in range(0, len(to_score), args.chunk):
        chunk = to_score[c:c + args.chunk]
        inp, out = work / f"chunk_{c // args.chunk:04d}_inputs.jsonl", work / f"chunk_{c // args.chunk:04d}_scores.jsonl"
        expected.append(out)
        text = "".join(json.dumps(it) + "\n" for it in chunk)
        if out.exists() and sum(1 for _ in open(out)) == len(chunk):
            check_chunk(inp, out, chunk, text)           # finished earlier: reuse only if unchanged
            continue
        if out.exists():
            out.unlink()                                 # incomplete chunk: redo it
        inp.write_text(text)
        run_candidate(inp, out, args)
        check_chunk(inp, out, chunk, text)               # the new chunk covers exactly its nodes
        print(f"chunk {c // args.chunk + 1}: {min(c + args.chunk, len(to_score))}/{len(to_score)} "
              f"scored nodes  ({time.time() - start:.0f}s)", flush=True)
    wall = time.time() - start

    extra = sorted(set(work.glob("chunk_*_scores.jsonl")) - set(expected))
    if extra:
        raise ValueError(f"unexpected chunk files from another run: {[f.name for f in extra[:3]]}. "
                         "Use a fresh --out.")
    scored = {}
    for f in expected:
        for r in read_jsonl(f):
            scored[r["node_id"]] = r
    configs = {json.dumps(r["verifier"], sort_keys=True) for r in scored.values()}
    if len(configs) > 1:
        raise ValueError("mixed verifier configurations across chunks. Use a fresh --out.")
    config = next(iter(scored.values()))["verifier"] if scored else None
    rows = []
    for it in items:
        if it["node_id"] in scored:
            rows.append(scored[it["node_id"]])
        else:
            r = model_free_row(it, "no_evidence" if not it["passages"] else "empty_answer")
            r["verifier"] = config                       # one consistent config for every row
            rows.append(r)
    Path(args.out).write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))

    status = Counter(r["status"] for r in rows)
    lat = sorted(r["cost"]["latency_ms"] for r in rows if r["status"] in ("ok", "invalid_claim"))
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = None
    summary = {"tree": args.tree, "nodes": len(rows), "status_counts": dict(status),
               "nodes_with_verifier_execution": len(lat),
               "nli_pairs": sum(r.get("windows") or 0 for r in rows),
               "nli_batches": sum(r.get("nli_batches") or 0 for r in rows),
               "qa2d_calls": sum(r.get("qa2d_calls") or 0 for r in rows),
               "verifier_calls_nli_batches_plus_qa2d": sum(r["cost"]["verifier_calls"] for r in rows),
               "input_tokens": sum(r["cost"]["input_tokens"] for r in rows),
               "output_tokens": sum(r["cost"]["output_tokens"] for r in rows),
               "sum_row_latency_s": sum(r["cost"]["latency_ms"] for r in rows) / 1000,
               "wall_time_s_this_invocation": round(wall, 1),
               "model_load_s_per_chunk": [round(t, 2) for t in LOAD_TIMES if t is not None],
               "per_node_latency_ms": {"mean": sum(lat) / len(lat) if lat else None,
                                       "p50": pct(0.5), "p95": pct(0.95)},
               "environment": environment(),
               "device": args.device, "claim_mode": args.claim_mode,
               "qa2d_revision_arg": args.revision, "git_commit": commit, "verifier": config}
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "verifier"}, indent=2))


def validate(args):
    """Same nodes two ways: the review-packet inputs as given, and rebuilt from the tree."""
    ref_items = list(read_jsonl(args.validate_inputs))
    passages = {p["docid"]: p for p in read_jsonl(args.passages)}
    tree = {n["node_id"]: n for n in read_jsonl(args.tree)}
    missing = [it["node_id"] for it in ref_items if it["node_id"] not in tree]
    if missing:
        raise ValueError(f"nodes not in this tree: {missing[:5]}")
    work = Path(args.out).with_suffix(".validate")
    work.mkdir(parents=True, exist_ok=True)
    ref_in, ref_out = work / "ref_inputs.jsonl", work / "ref_scores.jsonl"
    new_in, new_out = work / "wrapper_inputs.jsonl", work / "wrapper_scores.jsonl"
    for p in (ref_out, new_out):
        if p.exists():
            p.unlink()
    ref_in.write_text("".join(json.dumps(it) + "\n" for it in ref_items))
    new_in.write_text("".join(json.dumps(review_item(tree[it["node_id"]], passages)) + "\n"
                          for it in ref_items))
    run_candidate(ref_in, ref_out, args)
    run_candidate(new_in, new_out, args)
    ref = {r["node_id"]: r for r in read_jsonl(ref_out)}
    new = {r["node_id"]: r for r in read_jsonl(new_out)}
    ok = set(ref) == set(new)
    if not ok:
        print("Node coverage differs")
    exact = ["qid", "input_hash", "answer_hash", "context_docids", "has_evidence", "status",
             "claim_strategy", "claim_issues", "hypothesis", "converted_hypothesis",
             "conversion_answer_preserved", "windows"]
    for nid in sorted(set(ref) & set(new)):
        a, b = ref[nid], new[nid]
        bad = [f for f in exact if a.get(f) != b.get(f)]
        for f in ("grounding_score", "contradiction_score"):
            x, y = a.get(f), b.get(f)
            if not ((x is None and y is None) or
                    (x is not None and y is not None and abs(x - y) <= args.tolerance)):
                bad.append(f)
        bad += [f"cost.{f}" for f in ("verifier_calls", "input_tokens", "output_tokens")
                if a["cost"][f] != b["cost"][f]]
        ok &= not bad
        print(f"{'OK  ' if not bad else 'DIFF'} {nid}  status {a['status']}  "
              f"score {a.get('grounding_score')}" + (f"  differs: {bad}" if bad else ""))
    if not ok:
        raise SystemExit("\nVALIDATION FAILED: do not run the full split")
    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True)
    p.add_argument("--passages", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--revision", default="main", help="QA2D converter revision (frozen config)")
    p.add_argument("--claim-mode", choices=("v1", "guarded-v2"), default="guarded-v2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--validate-inputs", default=None)
    p.add_argument("--tolerance", type=float, default=1e-4)
    a = p.parse_args()
    validate(a) if a.validate_inputs else score_tree(a)
