# Numerical experiments of the theory section

Everything is run from the repository root. Outputs go to `theory/runs/`.

## Toy contraction experiment

`python theory/code/toy_contraction.py` (about 4 min; NumPy and Matplotlib, text typeset with LaTeX when a LaTeX
installation is found) writes to `theory/runs/toy_contraction/`:

* `toy_contraction_inits.{pdf,png,svg}`: for three starting points (spectral initializer, random start, zero-phase
  start), the landscape colored by the best contracting operator, the rollout of the local oracle, and the
  certified one-step gain of every operator along that rollout;
* `toy_contraction_region.{pdf,png,svg}`: the region-level certificates;
* `toy_contraction_inits_stats.json`: every number quoted in the paper for this experiment;
* `toy_contraction_inits_data.pkl.gz`: the data of the figures; `--plot-only` redraws them without recomputing.

Setup: a phase-only object with 3 pixels and 2 coded diffraction patterns, no noise. Modulo the global phase the
estimate has two relative phase errors, so the landscape is a surface over the torus. The library has three
gradient-type operators (WF, amplitude flow, RAF), each followed by the projection onto unit-modulus objects, with
one step size per operator tuned on 500 separate instances. For each operator the script evaluates the one-step
quotient and its pointwise certificate, over the landscape and along rollouts, and compares the fixed operators
with the local oracle and with random switching on 2,000 random instances per starting point.

`--figure single --init {spectral,random,zero}` draws the four-panel figure of one starting point, and `--masks L`
repeats either figure with another number of patterns. Checks: `python -m unittest tests.test_toy_contraction`.

## Advantage gap of the trained policy

These scripts need the released weights (the APR policy, Unrolled RAF and, for the training condition, the masks of
the training run) and the FFHQ-256 data.

```bash
# measurements (GPU): 20 images in the reference condition (L = 1, 30 dB, 600 iterations),
# 10 images in the training condition (L = 4, 24 iterations), and the early-forcing test
python theory/code/agent_advantage_gap.py --images 20
python theory/code/agent_advantage_gap.py --condition training --images 10
python theory/code/agent_force_early.py --images 20

# analysis (CPU): the numbers quoted in the paper, their image-clustered standard errors, and the figure
python theory/code/advantage_gap_analysis.py theory/runs/agent_advantage_gap
python theory/code/advantage_gap_clustered_se.py
python theory/code/advantage_gap_extra_stats.py
python theory/code/force_early_analysis.py theory/runs/agent_force_early
python theory/code/advantage_gap_figure.py theory/runs/agent_advantage_gap \
    theory/runs/agent_advantage_gap_training agent_advantage_gap.pdf
```

`agent_advantage_gap.py` replays the decisions of the frozen policy from copied solver states, with the ground
truth known: at selected iterations it applies each of the 24 solver/fidelity/prior combinations once, lets the
policy continue to the end of a block, and records the gains with common random numbers. From these it estimates
the advantage of every combination, the advantage gap (the gain of the best one-decision override), the one-step
regret and, along comparator paths, the terms of the comparator bound. `--images` and `--start-index` split the
work across processes. `agent_regret.py` holds the code shared by these scripts (loading the policy, stepping the
solver state, and the candidate actions).
