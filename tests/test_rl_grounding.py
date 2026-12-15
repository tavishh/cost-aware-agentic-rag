"""rl.grounding uses the verifier's shared helpers and its own strict loader,
which accepts invalid_claim rows (the Role 3 loader rejects them)."""
import json
import tempfile
import unittest
from pathlib import Path

import rl.grounding as g
import verifier.integration as vi
import verifier.score_nodes as sn


def nodes():
    return {"q1": {"node_id": "q1", "qid": "q1", "answer_call": {"text": "Paris"},
                   "context_docids": []},
            "q1/R": {"node_id": "q1/R", "qid": "q1", "answer_call": {"text": "Paris"},
                     "context_docids": ["d1"]},
            "q1/W": {"node_id": "q1/W", "qid": "q1", "answer_call": {"text": "bad claim"},
                     "context_docids": ["d2"]}}


def rows():
    def row(nid, ctx, status, score, has_ev, **extra):
        return {"schema_version": 1, "node_id": nid, "qid": "q1",
                "answer_hash": sn.fingerprint(nodes()[nid]["answer_call"]["text"]),
                "context_docids": ctx, "status": status, "grounding_score": score,
                "has_evidence": has_ev, "verifier": {"method": "fake"}, **extra}
    return [row("q1", [], "no_evidence", 0, False),
            row("q1/R", ["d1"], "ok", 0.8, True),
            row("q1/W", ["d2"], "invalid_claim", None, True, claim_issues=["x"])]


class TestRLGrounding(unittest.TestCase):
    def write(self, rs):
        d = tempfile.mkdtemp()
        p = Path(d) / "scores.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rs))
        return p

    def test_shared_helpers(self):
        self.assertIs(g.fingerprint, sn.fingerprint)
        self.assertIs(g.grounding_features, vi.grounding_features)
        self.assertEqual(g.GROUNDING_FEATURE_NAMES, vi.GROUNDING_FEATURE_NAMES)

    def test_accepts_invalid_claim(self):
        s = g.load_scores(self.write(rows()), nodes())
        self.assertEqual(g.grounding_features(s, "q1/W"), [0.0, 0.0, 1.0])
        self.assertEqual(g.grounding_features(s, "q1/R"), [0.8, 1.0, 1.0])
        with self.assertRaises(ValueError):           # the Role 3 loader does not
            vi.load_scores(self.write(rows()), nodes())

    def test_rejects_wrong_context_and_stale_answer(self):
        rs = rows(); rs[1]["context_docids"] = ["d9"]
        with self.assertRaisesRegex(ValueError, "context"):
            g.load_scores(self.write(rs), nodes())
        rs = rows(); rs[1]["answer_hash"] = sn.fingerprint("London")
        with self.assertRaisesRegex(ValueError, "stale"):
            g.load_scores(self.write(rs), nodes())

    def test_invalid_claim_needs_null_score_and_issues(self):
        rs = rows(); rs[2]["grounding_score"] = 0.5
        with self.assertRaises(ValueError):
            g.load_scores(self.write(rs), nodes())
        rs = rows(); rs[2]["claim_issues"] = []
        with self.assertRaises(ValueError):
            g.load_scores(self.write(rs), nodes())


if __name__ == "__main__":
    unittest.main()
