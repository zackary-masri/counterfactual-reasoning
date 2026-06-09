# Out-of-Distribution Counterfactual Reasoning in Small Language Models

Research project — Georgia Institute of Technology. Advisor: Prof. Vijay Madisetti.
**Status:** proposal / early implementation.

## The question

Counterfactual reasoning ("what would have happened if X had been different,
given what I observed") requires three steps — **abduction** (infer the hidden
state from the observation), **intervention** (change something), and
**prediction** (recompute). Recent work shows that:

- Even frontier models drop **25–40%** when a task requires the full procedure
  rather than plain interventional reasoning.
- The standard remedy, **supervised fine-tuning (SFT)**, improves
  *in-distribution* accuracy but *degrades out-of-distribution (OOD)*
  generalization.
- **Reinforcement learning (RL)** recovers generalization but is expensive.
- The obvious cheap alternatives — generic chain-of-thought and
  self-consistency prompting — give little benefit on hard counterfactual cases.

**This project** runs a rigorous **head-to-head** of training-free prompting vs.
SFT vs. RL on OOD counterfactual reasoning, and — where the cheap methods fall
short — **diagnoses** whether the bottleneck is a *planning* failure (the model
never attempts abduction; a prompt can fix it) or an *execution* failure (it
attempts abduction but computes it wrong; a prompt cannot fix it). All
experiments target small open models (Qwen-2.5 1.5B/3B/7B) for reproducibility
on a single GPU.

## Repository contents

- `prototype/executable_counterfactuals_demo.py` — a minimal, dependency-free
  generator of counterfactual problems. Each problem is a tiny program with one
  hidden latent; the script solves it via abduction → intervention → prediction
  and reports how many problems genuinely require abduction. This is the seed of
  the evaluation harness.
- `prototype/executable_counterfactuals_demo.jsonl` — sample generated eval set.
- `experiments/` — Phase 1–3 code (to be added).
- `paper/` — optional copy of the LaTeX write-up (canonical version lives in Overleaf).

## Running the prototype

No GPU or installation required.

```bash
python3 prototype/executable_counterfactuals_demo.py
```

Or paste the file into a Google Colab cell and run it. Expected output: three
worked examples showing the three reasoning steps, plus a line reporting the
fraction of problems that require abduction (~48%).

## Papers

### Core (build on these)
- **Executable Counterfactuals: Improving LLMs' Causal Reasoning Through Code**
  (Vashishtha et al., ICLR 2026) — the anchor / documented gap.
  Paper: https://arxiv.org/abs/2510.01539 · Code: https://github.com/AniketVashishtha/Executable_Counterfactuals
- **CLadder: Assessing Causal Reasoning in Language Models** (Jin et al., NeurIPS 2023)
  — second benchmark (counterfactual rung).
  Paper: https://arxiv.org/abs/2312.04350 · Code: https://github.com/causalNLP/cladder · Data: https://huggingface.co/datasets/causalNLP/cladder

### Supporting (motivation and context)
- How and Why LLMs Generalize — https://arxiv.org/abs/2512.24063
- RL Is Neither a Panacea Nor a Mirage — https://arxiv.org/abs/2508.16546
- Can LLMs Reconcile Knowledge Conflicts in Counterfactual Reasoning — https://arxiv.org/abs/2506.15732
- Thinking Fast, Thinking Wrong — https://arxiv.org/abs/2604.10511
- CounterLogic (Flying Pigs, FaR and Beyond) — https://arxiv.org/abs/2505.22318
- Step-Back Prompting — https://arxiv.org/abs/2310.06117
- Causality for Large Language Models (survey) — https://arxiv.org/abs/2410.15319

## Roadmap

1. **Phase 1 — Baseline (RQ1):** reproduce the SFT in-distribution gain and
   OOD loss on Qwen-2.5, using the executable-counterfactuals suite + CLadder.
2. **Phase 2 — Head-to-head (RQ2):** training-free methods (targeted abduction
   prompting, in-context demonstrations) vs. SFT vs. an RL reference, on
   in-distribution / OOD / cross-domain splits, measuring accuracy and cost.
3. **Phase 3 — Diagnosis (RQ3):** decompose errors into planning vs. execution
   failures to localize where the cheap methods break.
