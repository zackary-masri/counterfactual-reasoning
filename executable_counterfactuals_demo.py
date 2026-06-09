"""
Executable Counterfactuals -- minimal working prototype
Project: cheap, training-free recovery of out-of-distribution counterfactual
         reasoning in LLMs.

This implements the core data-generation mechanism behind the "executable
counterfactuals" framework (Vashishtha et al., ICLR 2026, arXiv:2510.01539).
Each problem is a tiny program (a structural causal mechanism) with one
UNOBSERVED latent variable u. Answering the counterfactual question requires
all three of Pearl's steps:

    1. ABDUCTION    : infer the latent u consistent with the observed
                      (input, output) pair.
    2. INTERVENTION : replace the input,  do(x = x_cf).
    3. PREDICTION   : re-run the mechanism with the abduced u and new input.

We also compute an "interventional-only" answer that SKIPS abduction. The
fraction of problems where the two answers disagree is exactly the slice of
difficulty naive evaluations miss -- the slice frontier models drop 25-40% on.

No external dependencies. Python 3.8+.
"""

import json, random
from dataclasses import dataclass, asdict
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# 1. A library of structural mechanisms f(x, u), each with one binary latent u.
# ---------------------------------------------------------------------------
@dataclass
class Mechanism:
    name: str
    fn: Callable[[int, int], int]            # f(x, u) -> y
    src: str                                 # readable source, shown in prompt

MECHANISMS = [
    Mechanism("branch_scale_offset",
              lambda x, u: x * 2 if u == 1 else x + 10,
              "def f(x, u):\n    if u == 1:\n        return x * 2\n    else:\n        return x + 10"),
    Mechanism("branch_sign",
              lambda x, u: x - 4 if u == 1 else -x + 4,
              "def f(x, u):\n    if u == 1:\n        return x - 4\n    else:\n        return -x + 4"),
    Mechanism("branch_square_linear",
              lambda x, u: x * x if u == 1 else 3 * x,
              "def f(x, u):\n    if u == 1:\n        return x * x\n    else:\n        return 3 * x"),
]
MECH_BY_NAME = {m.name: m for m in MECHANISMS}


# ---------------------------------------------------------------------------
# 2. The three Pearl steps as ground-truth oracles.
# ---------------------------------------------------------------------------
def abduce(mech: Mechanism, x_obs: int, y_obs: int, u_domain=(0, 1)) -> Optional[int]:
    """Unique latent u consistent with the observation, or None if ambiguous."""
    consistent = [u for u in u_domain if mech.fn(x_obs, u) == y_obs]
    return consistent[0] if len(consistent) == 1 else None

def counterfactual(mech, x_obs, y_obs, x_cf) -> Optional[int]:
    """Ground truth: abduce u from the observation, then predict f(x_cf, u)."""
    u = abduce(mech, x_obs, y_obs)
    return None if u is None else mech.fn(x_cf, u)

def interventional_only(mech, x_cf, u_default=1) -> int:
    """Naive answer that SKIPS abduction and assumes a default latent."""
    return mech.fn(x_cf, u_default)


# ---------------------------------------------------------------------------
# 3. Problem generator.
# ---------------------------------------------------------------------------
@dataclass
class CFProblem:
    mechanism: str
    x_obs: int
    y_obs: int
    x_cf: int
    answer_counterfactual: int           # requires abduction (ground truth)
    answer_interventional_only: int      # skips abduction (naive)
    requires_abduction: bool             # True iff the two answers differ
    prompt: str

def make_problem(rng) -> Optional[CFProblem]:
    mech = rng.choice(MECHANISMS)
    u_true = rng.choice((0, 1))
    x_obs = rng.randint(1, 9)
    y_obs = mech.fn(x_obs, u_true)
    if abduce(mech, x_obs, y_obs) is None:        # keep abduction well-posed
        return None
    x_cf = rng.randint(1, 9)
    if x_cf == x_obs:                              # require a real intervention
        return None
    ans_cf = counterfactual(mech, x_obs, y_obs, x_cf)
    ans_int = interventional_only(mech, x_cf)
    if ans_cf is None:
        return None
    prompt = (f"Consider the following program:\n\n{mech.src}\n\n"
              f"u is a hidden value that is either 0 or 1 and never changes.\n"
              f"We observed that f({x_obs}, u) = {y_obs}.\n"
              f"Question: if the input had been {x_cf} instead of {x_obs} "
              f"(same hidden u), what would f({x_cf}, u) be?")
    return CFProblem(mech.name, x_obs, y_obs, x_cf, ans_cf, ans_int,
                     ans_cf != ans_int, prompt)

def generate(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        p = make_problem(rng)
        if p is not None:
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# 4. Run: build a small eval set, show worked examples, report the gap.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    problems = generate(200, seed=42)
    out_path = "executable_counterfactuals_demo.jsonl"
    with open(out_path, "w") as fh:
        for p in problems:
            fh.write(json.dumps(asdict(p)) + "\n")

    print("=" * 72)
    print(" SAMPLE EXECUTABLE-COUNTERFACTUAL PROBLEMS  (abduction-intervention-prediction)")
    print("=" * 72)
    for p in problems[:3]:
        mech = MECH_BY_NAME[p.mechanism]
        u = abduce(mech, p.x_obs, p.y_obs)
        print(p.prompt)
        print(f"   step 1  abduction    : only u with f({p.x_obs},u)={p.y_obs} is  u={u}")
        print(f"   step 2  intervention : do(x={p.x_cf})")
        print(f"   step 3  prediction   : f({p.x_cf},{u}) = {p.answer_counterfactual}   <-- ground truth")
        print(f"           naive 'skip-abduction' answer would be {p.answer_interventional_only}")
        print("-" * 72)

    need = sum(p.requires_abduction for p in problems)
    print(f"\nGenerated {len(problems)} well-posed counterfactual problems.")
    print(f"{need}/{len(problems)} ({100*need/len(problems):.0f}%) genuinely REQUIRE abduction")
    print("   (a model that skips it -- i.e. does interventional-only reasoning -- gets these wrong).")
    print(f"Saved eval set -> {out_path}")
