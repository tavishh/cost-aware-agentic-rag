# cost-aware-agentic-rag

**A small learned controller for RAG that decides, per question, whether to answer, retrieve, rewrite the query and retrieve again, or abstain, trading accuracy against hallucination and retrieval cost.**

CS 5100 (Foundations of Artificial Intelligence), Northeastern University, Fall 2026.
Team: Chengchi (Chester) Jiang, Debbie Viona, Arja Sadhukhan, Tavish Hookoom.

---

## Overview

Standard RAG pipelines retrieve for every question. That is wasteful when the model already knows the answer, and it does not stop hallucination: with insufficient evidence, models often answer confidently instead of saying "I don't know".

We frame the decision as an MDP over a frozen LLM (Llama-3.1-8B-Instruct):

| Action | Effect |
|---|---|
| `ANSWER` | commit to the current draft (+1 if correct, −λ if wrong) |
| `RETRIEVE` | retrieve passages for the current query and redraft |
| `REWRITE` | rewrite the query, retrieve and redraft (one extra LLM call) |
| `ABSTAIN` | decline to answer (reward 0) |

Each retrieval costs 0.05 and each LLM call 0.02. Correctness is strict whole-word InAcc (substring InAcc is reported alongside).

All generations and retrievals are **precomputed as 15-node trees** per question (root plus every RETRIEVE/REWRITE path up to depth 3), so policies are trained and evaluated without calling the LLM. On these trees we compare:

- **Fixed paths:** never retrieve, retrieve once, retrieve 3 times, and the best fixed path chosen on dev
- **Tuned confidence threshold** (the strongest simple baseline in recent adaptive-RAG studies)
- **Fitted Q-iteration (FQI)**, our learned policy, on 17 cheap features (confidence, retrieval and path signals)
- **Oracle**, computed exactly by backward induction, as an upper bound

## Main result

Across NQ (BM25 and e5), HotpotQA, 2WikiMultiHopQA and MuSiQue, FQI beats the tuned threshold with a 95% paired-bootstrap CI excluding zero in 15 of 60 test comparisons and loses in 1 (`results/summary/test_summary.md`). Gains are largest when abstention is allowed and costs are low or high; without abstention, FQI and the threshold are mostly tied. An exploratory grounding-verifier feature did not improve FQI (`results/grounding/`).

## Repository layout

```
cache/       Role 1: retrieval caches and 15-node tree building (GPU, vLLM)
retrieval/   Role 1: BM25 and e5 retrieval, multi-hop corpora, retrieval evaluation
eval/        Role 2: baseline evaluation harness (fixed paths, accuracy oracle)
common/      shared schemas and the tree-node adapter
verifier/    Role 3: grounding verifier (NLI + QA2D), audits, tree scoring wrapper
rl/          Role 4: MDP environment, features, threshold baseline, FQI, DQN, oracle, sweeps
scripts/     cluster jobs and the dev/test evaluation protocol
results/     committed CSVs, plots and summaries used in the report
tests/       unit tests (no GPU or model downloads needed)
docs/        Role 3 contract and grounding audits
```

## Setup

```bash
git clone https://github.com/tavishh/cost-aware-agentic-rag.git
cd cost-aware-agentic-rag
pip install -r requirements.txt              # RL and evaluation
pip install -r requirements-verifier.txt     # only to run the grounding verifier
```

Download the cached trees into `outputs/tree/` (NQ with BM25 and e5, and the multi-hop datasets). Both Hugging Face datasets are public.

```bash
hf download cost-aware-rag/nq-tree15-llama31 --repo-type dataset --local-dir outputs/tree
hf download cost-aware-rag/mh-tree15-llama31 --repo-type dataset --local-dir outputs/tree
```

The grounding-verifier scores for the exploratory grounding check are committed in compressed form:

```bash
mkdir -p outputs/verifier
gunzip -c results/grounding/bm25_ddev_guarded_v2.jsonl.gz > outputs/verifier/bm25_ddev_guarded_v2.jsonl
```

All commands below run from the repo root.

## Reproducing the results

**Tests**

```bash
PYTHONPATH=. python3 -m unittest discover -s tests
```

**Baseline accuracy and token cost** (Role 2, writes the numbers in `results/eval/harness_nq.txt`)

```bash
python3 eval/harness.py
```

**RL policies on one split** (FQI vs threshold vs fixed paths vs oracle, with paired bootstrap CIs)

```bash
T=outputs/tree
python3 -m rl.sweep \
  --train $T/nq_dtrain_dpr_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl \
  --dev   $T/nq_ddev_dpr_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl \
  --lams 0.5 --seeds 0 --out outputs/rl/check
```

Expected on NQ BM25 dev at λ = 0.5: retrieve once +0.162, threshold +0.200, oracle +0.688, and FQI about +0.21 (5-seed range +0.207 to +0.221 in `results/nq/sweep_bm25_5seeds.csv`). A single FQI seed can differ across hardware and PyTorch versions; the fixed policies and the oracle are exact.

**Full protocol for one dataset** (λ sweep with 5 FQI seeds, cost sweeps with and without abstention). The test phase refuses to run before the dev phase and refuses to run twice, so each test set is evaluated once:

```bash
bash scripts/run_protocol.sh hotpotqa $T/hotpotqa_dtrain_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl \
  $T/hotpotqa_ddev_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl \
  $T/hotpotqa_test_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl dev
# then the same command with `test`; CSVs and plots are copied to results/hotpotqa/
python3 -m rl.aggregate      # results/summary/test_summary.{md,png}
```

The same protocol produced `results/musique/` and `results/2wiki/`. The NQ results in `results/nq/` were produced with the same `rl.sweep` settings before the protocol script existed.

**Grounding feature (exploratory, BM25 NQ dev)**

```bash
DV=$T/nq_ddev_dpr_tree15_Llama-3.1-8B-Instruct_accumulate.jsonl
G=outputs/verifier/bm25_ddev_guarded_v2.jsonl
python3 -m rl.grounding --tree $DV --scores $G                          # correctness_check_ddev.txt
python3 -m rl.crossfit --tree $DV --scores $G --c_ver 0 --out outputs/rl/crossfit_ddev   # crossfit_ddev_cver0.csv
```

The score file was produced by the frozen verifier with `scripts/verifier_ddev.sbatch` (GPU) and is committed as `results/grounding/bm25_ddev_guarded_v2.jsonl.gz` (see Setup); see [verifier/README.md](verifier/README.md) and [docs/role3_contract.md](docs/role3_contract.md).

**Rebuilding the trees** (Role 1, GPU with vLLM and Pyserini) is documented in [cache/README.md](cache/README.md). Tree-level summaries are in `results/trees/tree15_summaries_strict.txt`.

## Results files

| File | Produced by |
|---|---|
| `results/eval/harness_nq.txt` | `eval/harness.py` |
| `results/retrieval/hitk_nq_test.txt` | `retrieval/compare_hitk.py` (NQ test Hit@k, BM25 vs e5) |
| `results/trees/tree15_summaries_strict.txt` | `cache/tree_summary.py` |
| `results/{nq,hotpotqa,2wiki,musique}/` | `rl.sweep` / `scripts/run_protocol.sh` |
| `results/summary/test_summary.{md,png}` | `rl.aggregate` |
| `results/grounding/` | `rl.grounding`, `rl.crossfit`, `verifier/score_tree.py` |

## Related work

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.*
- Trivedi et al. (2023). *Interleaving Retrieval with Chain-of-Thought Reasoning (IRCoT).*
- Asai et al. (2023). *Self-RAG.*
- Jeong et al. (2024). *Adaptive-RAG.*
- Tang et al. (2025). *MBA-RAG.*
- Joren et al. (2025). *Sufficient Context.*
- Moskvoretskii et al. (2025). *Adaptive Retrieval Without Self-Knowledge? Bringing Uncertainty Back Home.*

## License

MIT
