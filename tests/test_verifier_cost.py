"""Verifier cost (c_ver) in the environment, the oracle and the FQI targets.
Toy tree: root q1 with children q1/R and q1/W. Only q1/R is a verifier node
(status ok/invalid_claim); q1/W stands in for an empty answer, which is free."""
import unittest
from argparse import Namespace
from unittest import mock

import torch

import rl.fqi as fqi_mod
from common.schemas import Action
from rl.dqn import action_mask
from rl.env import ACTIONS, TreeEnv
from rl.oracle import action_value, solve

C_RET, C_LLM, C_VER = 0.05, 0.02, 0.01


def toy_tree():
    def node(nid, step, answer):
        return {"node_id": nid, "qid": "q1", "step": step,
                "parent_id": None if step == 0 else "q1", "gold": ["Paris"],
                "answer_call": {"text": answer}}
    nodes = {"q1": node("q1", 0, "London"),
             "q1/R": node("q1/R", 1, "Paris"),
             "q1/W": node("q1/W", 1, "Paris")}
    return nodes, {"q1": "q1"}


def env(c_ver, ver_nodes=frozenset({"q1/R"})):
    nodes, roots = toy_tree()
    return TreeEnv(nodes, roots, lam=1.0, c_ret=C_RET, c_llm=C_LLM,
                   c_ver=c_ver, ver_nodes=ver_nodes)


class TestEnv(unittest.TestCase):
    def test_ver_cost_only_on_verifier_nodes(self):
        e = env(C_VER)
        self.assertEqual(e.ver_cost("q1/R"), C_VER)
        self.assertEqual(e.ver_cost("q1/W"), 0.0)
        self.assertEqual(e.ver_cost("q1"), 0.0)

    def test_ver_cost_zero_when_off(self):
        self.assertEqual(env(0.0).ver_cost("q1/R"), 0.0)

    def test_ver_nodes_none_charges_every_child(self):
        self.assertEqual(env(C_VER, ver_nodes=None).ver_cost("q1/W"), C_VER)

    def test_step_reward(self):
        e = env(C_VER)
        e.reset("q1")
        _, r, _, _ = e.step(Action.RETRIEVE)
        self.assertAlmostEqual(r, -C_RET - C_LLM - C_VER)
        e.reset("q1")
        _, r, _, _ = e.step(Action.REWRITE)
        self.assertAlmostEqual(r, -C_RET - 2 * C_LLM)        # q1/W is not a verifier node


class TestOracle(unittest.TestCase):
    def test_action_values(self):
        for c in (0.0, C_VER):
            e = env(c)
            value, _ = solve(e)
            self.assertAlmostEqual(action_value(e, "q1", Action.RETRIEVE, value),
                                   -C_RET - C_LLM - c + 1.0)
            self.assertAlmostEqual(action_value(e, "q1", Action.REWRITE, value),
                                   -C_RET - 2 * C_LLM + 1.0)


class TestFQITargets(unittest.TestCase):
    def targets(self, c_ver):
        """Run fqi with a fake regressor (Q = 0 everywhere) and record the targets."""
        nodes, roots = toy_tree()
        ids = list(nodes)
        idx = {i: k for k, i in enumerate(ids)}
        X = torch.zeros(len(ids), 3)
        M = torch.tensor([action_mask(nodes, i) for i in ids], dtype=torch.bool)
        seen = {}

        def fake_fit(Xd, Md, Y, args):
            seen[len(seen)] = Y.clone()
            return lambda x: torch.zeros(x.shape[0], len(ACTIONS))

        args = Namespace(lam=1.0, c_ret=C_RET, c_llm=C_LLM, c_ver=c_ver,
                         ver_nodes={"q1/R"})
        with mock.patch.object(fqi_mod, "fit_depth", fake_fit):
            fqi_mod.fqi(nodes, roots, idx, X, M, args)
        return seen[3][0]                                     # depth 0 (fit last), the root

    def test_targets(self):
        for c in (0.0, C_VER):
            y = self.targets(c)
            self.assertAlmostEqual(float(y[ACTIONS.index(Action.ANSWER)]), -1.0)
            self.assertAlmostEqual(float(y[ACTIONS.index(Action.RETRIEVE)]), -C_RET - C_LLM - c, places=6)
            self.assertAlmostEqual(float(y[ACTIONS.index(Action.REWRITE)]), -C_RET - 2 * C_LLM, places=6)


if __name__ == "__main__":
    unittest.main()
