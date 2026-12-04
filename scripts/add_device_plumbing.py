"""Add explicit device plumbing to verifier/experiment.py (frozen commit a732bee), as the
handoff README requires for GPU execution. Scoring semantics are unchanged:

  * run(..., device="cpu"): the QA2D converter, its encoded inputs and the NLI backend
    all go to `device`; the default stays CPU, so CPU behaviour is identical;
  * float32 kept; TF32 disabled on CUDA; CUDA synchronised before timing measurements;
  * new per-row counters nli_batches and qa2d_calls (existing fields unchanged:
    cost.verifier_calls still = NLI batches + QA2D calls, as before);
  * model-load time stored in LAST_LOAD_S (read by verifier/score_tree.py), and the
    converter device added to the recorded config.

Every edit must match the frozen text exactly once, otherwise nothing is written.
Run from the repo root:  python3 scripts/add_device_plumbing.py && git diff verifier/experiment.py
"""
from pathlib import Path

PATH = Path("verifier/experiment.py")
EDITS = [
    ('def run(inputs, output, cache_dir, revision="main", claim_mode="v1"):\n'
     '    import torch\n',
     'LAST_LOAD_S = None   # model-load time of the latest run(), for execution logging\n\n\n'
     'def run(inputs, output, cache_dir, revision="main", claim_mode="v1", device="cpu"):\n'
     '    global LAST_LOAD_S\n'
     '    import torch\n'
     '    if device != "cpu":\n'
     '        torch.backends.cuda.matmul.allow_tf32 = False   # float32 parity with CPU\n'
     '        torch.backends.cudnn.allow_tf32 = False\n'
     '    load_start = time.perf_counter()\n'),
    ('cache_dir=cache_dir).eval()\n',
     'cache_dir=cache_dir).eval().to(device)\n'),
    ('backend = NLIBackend(revision="fa2804872c3b4bd748f38c0185cc85775361e735", cache_dir=cache_dir)\n',
     'backend = NLIBackend(revision="fa2804872c3b4bd748f38c0185cc85775361e735", cache_dir=cache_dir,\n'
     '                         device=device)\n'
     '    if device != "cpu":\n'
     '        torch.cuda.synchronize()\n'
     '    LAST_LOAD_S = time.perf_counter() - load_start\n'),
    ('"conversion_guard": "all answer content tokens or fallback raw QA"}\n',
     '"conversion_guard": "all answer content tokens or fallback raw QA",\n'
     '              "converter_device": device}\n'),
    ('generated = converter.generate(**encoded,',
     'generated = converter.generate(**{k: v.to(device) for k, v in encoded.items()},'),
    ('            conversion_ms = (time.perf_counter()-start)*1000\n',
     '            if device != "cpu":\n'
     '                torch.cuda.synchronize()\n'
     '            conversion_ms = (time.perf_counter()-start)*1000\n'),
    ('            result["cost"]["verifier_calls"] += conversion_calls\n',
     '            nli_batches = result["cost"]["verifier_calls"]   # NLI forward batches only\n'
     '            result["cost"]["verifier_calls"] += conversion_calls\n'),
    ('row = {"schema_version": 1, "node_id": item["node_id"], "qid": item["qid"],\n',
     'row = {"schema_version": 1, "node_id": item["node_id"], "qid": item["qid"],\n'
     '                   "nli_batches": nli_batches, "qa2d_calls": conversion_calls,\n'),
]

text = PATH.read_text()
for old, new in EDITS:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"Expected exactly one match, found {n}, for:\n{old}\nNothing written.")
    text = text.replace(old, new)
PATH.write_text(text)
print("Patched verifier/experiment.py. Review with: git diff verifier/experiment.py")
