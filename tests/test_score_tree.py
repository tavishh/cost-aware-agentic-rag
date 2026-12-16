"""Tree-wrapper tests with a fake experiment.run: roots, empty answers, invalid claims,
missing passages, context order/duplicates, resume and config consistency.
These test plumbing only, not verifier accuracy."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from verifier.score_nodes import fingerprint


def fake_run(inputs, output, cache_dir, revision="main", claim_mode="v1", device="cpu"):
    """Stands in for verifier.experiment.run: 'bad' answers become invalid_claim."""
    from verifier.score_tree import full_input
    fake_run.calls += 1
    with open(output, "x") as f:
        for line in open(inputs):
            it = json.loads(line)
            bad = "bad" in it["answer"]
            f.write(json.dumps({
                "schema_version": 1, "node_id": it["node_id"], "qid": it["qid"],
                "input_hash": fingerprint(full_input(it)),
                "answer_hash": fingerprint(it["answer"]),
                "context_docids": [p["docid"] for p in it["passages"]], "has_evidence": True,
                "status": "invalid_claim" if bad else "ok",
                "grounding_score": None if bad else 0.7, "claim_issues": ["x"] if bad else [],
                "windows": 0 if bad else 4, "nli_batches": 0 if bad else 1, "qa2d_calls": 1,
                "cost": {"verifier_calls": 1 if bad else 2, "input_tokens": 9,
                         "output_tokens": 3, "latency_ms": 2.0},
                "verifier": {"method": "fake", "device": device}}) + "\n")


fake_run.calls = 0

PASSAGES = [{"docid": "d1", "title": "T", "text": "One. Two."},
            {"docid": "d2", "title": "", "text": "Three."}]


def node(nid, qid, step, answer, ctx):
    return {"node_id": nid, "qid": qid, "step": step, "question": "Who?",
            "answer_call": {"text": answer}, "context_docids": ctx, "gold": ["PRIVATE"]}


class ScoreTreeTests(unittest.TestCase):
    def setUp(self):
        # Patch the real module's run() (other test files import verifier.experiment too,
        # so replacing the module object would not reach the wrapper).
        patcher = mock.patch.multiple("verifier.experiment", run=fake_run, LAST_LOAD_S=0.5)
        patcher.start()
        self.addCleanup(patcher.stop)
        import verifier.score_tree as st
        self.st = st
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "p.jsonl").write_text("".join(json.dumps(p) + "\n" for p in PASSAGES))
        self.nodes = [node("q", "q", 0, "A", []),
                      node("q/R", "q", 1, "A", ["d1", "d2", "d1"]),
                      node("q/W", "q", 1, " ", ["d2"]),
                      node("q/R/R", "q", 2, "bad", ["d1"])]
        self.write_tree(self.nodes)

    def write_tree(self, nodes):
        (self.dir / "t.jsonl").write_text("".join(json.dumps(n) + "\n" for n in nodes))

    def args(self, **kw):
        a = dict(tree=str(self.dir / "t.jsonl"), passages=str(self.dir / "p.jsonl"),
                 out=str(self.dir / "out" / "s.jsonl"), cache_dir="c", revision="r",
                 claim_mode="guarded-v2", device="cpu", chunk=2000, limit=0,
                 validate_inputs=None, tolerance=1e-4)
        a.update(kw)
        return Namespace(**a)

    def rows(self):
        return {r["node_id"]: r for r in map(json.loads, open(self.dir / "out" / "s.jsonl"))}

    def test_special_cases(self):
        self.st.score_tree(self.args())
        r = self.rows()
        self.assertEqual(list(r), ["q", "q/R", "q/W", "q/R/R"])           # tree order kept
        self.assertEqual((r["q"]["status"], r["q"]["grounding_score"], r["q"]["has_evidence"]),
                         ("no_evidence", 0.0, False))                    # root: no work
        self.assertEqual(r["q"]["cost"]["verifier_calls"], 0)
        self.assertEqual((r["q/W"]["status"], r["q/W"]["grounding_score"]), ("empty_answer", None))
        self.assertEqual((r["q/R/R"]["status"], r["q/R/R"]["grounding_score"]), ("invalid_claim", None))
        self.assertEqual(r["q/R/R"]["cost"]["verifier_calls"], 1)         # conversion work kept
        self.assertEqual(r["q/R"]["context_docids"], ["d1", "d2", "d1"])  # order and duplicates
        configs = {json.dumps(x["verifier"], sort_keys=True) for x in r.values()}
        self.assertEqual(len(configs), 1)                                 # one config for all rows
        s = json.loads((self.dir / "out" / "s.summary.json").read_text())
        self.assertEqual((s["nli_pairs"], s["nli_batches"], s["qa2d_calls"]), (4, 1, 2))
        self.assertEqual(s["nodes_with_verifier_execution"], 2)

    def test_gold_never_reaches_the_scorer(self):
        self.st.score_tree(self.args())
        inputs = "".join(p.read_text() for p in (self.dir / "out" / "s.work").glob("*_inputs.jsonl"))
        self.assertNotIn("PRIVATE", inputs)

    def test_missing_passage_is_an_error(self):
        self.write_tree(self.nodes + [node("q/R/W", "q", 2, "A", ["nope"])])
        with self.assertRaises(KeyError):
            self.st.score_tree(self.args())

    def test_resume_skips_finished_chunks(self):
        self.st.score_tree(self.args(chunk=1))
        before = fake_run.calls
        self.st.score_tree(self.args(chunk=1))
        self.assertEqual(fake_run.calls, before)

    def test_resume_rejects_changed_answer(self):
        # Arja's reproduction: score with chunk=1, change q/R's answer, rerun in the same dir.
        self.st.score_tree(self.args(chunk=1))
        self.nodes[1] = node("q/R", "q", 1, "B", ["d1", "d2", "d1"])
        self.write_tree(self.nodes)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.st.score_tree(self.args(chunk=1))

    def test_resume_rejects_changed_settings(self):
        self.st.score_tree(self.args(chunk=1))
        for change in (dict(revision="other"), dict(claim_mode="v1"), dict(device="cuda"),
                       dict(chunk=2)):
            with self.assertRaises(SystemExit):
                self.st.score_tree(self.args(**{"chunk": 1, **change}))

    def test_resume_rejects_stale_rows(self):
        self.st.score_tree(self.args(chunk=1))
        out = self.dir / "out" / "s.work" / "chunk_0000_scores.jsonl"
        row = json.loads(out.read_text())
        row["answer_hash"] = fingerprint("old answer")
        out.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.st.score_tree(self.args(chunk=1))

    def test_rejects_extra_chunks_and_old_work_dirs(self):
        self.st.score_tree(self.args(chunk=1))
        work = self.dir / "out" / "s.work"
        (work / "chunk_0009_scores.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "another run"):
            self.st.score_tree(self.args(chunk=1))
        (work / "chunk_0009_scores.jsonl").unlink()
        (work / "run_config.json").unlink()                  # a work dir from before this check
        with self.assertRaises(SystemExit):
            self.st.score_tree(self.args(chunk=1))


if __name__ == "__main__":
    unittest.main()
