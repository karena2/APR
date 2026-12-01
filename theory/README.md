# Numerical illustration of the theory section

Toy experiment for Section 5 of the paper (conditional analysis of policy-selected operators), kept separate
from the main experiments (same convention as `ablations/` and `real_data/`).

`python theory/code/toy_contraction.py` (about 2 min, NumPy and Matplotlib; text is typeset with LaTeX when a
LaTeX installation is found) writes to `theory/runs/toy_contraction/`:

* `toy_contraction_inits.{pdf,png,svg}`: the figure of Section 5.3 (copy the PDF to the paper's `Figures/`): for
  three starting points (spectral initializer, random start, zero-phase start), (a) the landscape colored by the
  best contracting operator, (b) a top view with the rollout of the local oracle and (c) the certified one-step
  gain `10 log10(1 / q_d)` of every operator at each iteration of that rollout (hollow markers: the actual gain
  where it is larger; top strip: the oracle's choice); the titles of (b) give the fixed solver with the largest
  mean contraction along its own rollout, `10 log10(V_0 / V_K) / K` dB per iteration, and the iteration counts;
* `toy_contraction_region.{pdf,png,svg}`: the second figure of Section 5.3 (also copied to `Figures/`), the
  region-level certificates: (a) for the displayed instance, the worst-case certified gain over the ball of
  radius `r` around the solution, for each operator and for the best operator at each state, with the distances
  of the three starting points; (b) the share of the 2,000 random instances whose ball of radius `r` is certified;
* `toy_contraction_inits_stats.json`: every number quoted in Section 5.3 and its table (`region_certificates`
  holds the region-level numbers);
* `toy_contraction_inits_data.pkl.gz`: what the figures are drawn from; `--plot-only` redraws them from it
  without recomputing (about 15 s).

The full run takes about 4 min, most of it for the region-level certificates.

Region-level certificates. Proposition 1 holds at one state; on the ball `B_r = {dist(x, x*) <= r}` its constant
is `mu_d(r) = inf mu_d` and the factor it certifies is `rho_d(r) = 1 - 2 eta_d mu_d(r) = sup q_d`. The certified
radius is the largest `r` with `rho_d(r) < 1`. A rollout that starts inside stays inside and satisfies
`V_{k+1} <= rho_d(sqrt(V_k)) V_k`, which bounds its iterations from `V_0` alone. The suprema are taken over a
grid on the torus (step 0.0175 rad for the random instances, 0.0033 rad for the displayed one) plus rings of
points around the solution (1 degree apart). To allow for the resolution, the certified radius is reduced by one
grid step and the bound reads `rho_d` one grid step farther out than the current distance.

Setup: a phase-only object with 3 pixels, 2 coded diffraction patterns (`N_MASKS`), no noise. Modulo the global
phase the estimate has two relative phase errors, so the whole landscape is a surface over the torus. The
library (`KINDS`) has three gradient-type operators (WF, amplitude flow, RAF), each followed by the projection
onto unit-modulus objects, with one step size per operator tuned on 500 separate instances (spectral starts; the
same step sizes are used for every starting point). TWF is implemented but left out: near the solution it
coincides with amplitude flow, so the oracle would only break ties between the two. For each operator the script
evaluates the one-step quotient `Q_d` and the pointwise certificate `q_d` (Definition 1 and Proposition 1), over
the landscape and along rollouts, and compares the fixed operators with the local oracle `argmin_d Q_d` and with
random switching on 2,000 random instances per starting point. The displayed instance is the test instance,
among those where every policy converges from the three starting points, whose iteration counts are closest to
the medians.

The zero-phase start is x0 = (1, 1, 1). Because the true object has uniformly random phases, it is, relative to
the solution, distributed like the random start; the two differ only by sampling.

`python theory/code/toy_contraction.py --figure single --init {spectral,random,zero}` writes the four-panel
figure of one starting point (`toy_contraction.*`, `toy_contraction_random.*`, `toy_contraction_zero.*`): panels
(a) and (b), (c) the certified one-step gain of every operator along the oracle rollout, and (d) the distance to
the solution per iteration for the fixed operators, the oracle and random switching.

`--masks L` repeats either figure with another number of coded diffraction patterns (file names end in `_L<L>`;
the default, 2, has no suffix).

Sanity checks: `python -m unittest tests.test_toy_contraction`.

## One-step regret of the trained agent (Assumption 2)

`python theory/code/agent_regret.py --images 20` (about 2 min per image on a GPU) measures the one-step
local-oracle regret of the paper's trained policy (B12 checkpoint) in its reference evaluation (FFHQ-256
validation, L = 1, 30 dB, 600 iterations, sampled actions). At 30 iterations of each rollout it applies 170
candidate actions for one step from the agent's exact state (the 24 solver/likelihood/prior combinations with
the executed parameters, the same combinations on a grid of the continuous parameters, and 16 actions sampled
from the policy) and records their PSNR gains. The regret is the best gain minus the mean gain of the sampled
actions. The rollout is the agent's own (checked with `--check`: identical to `Agent.switcher` with the same
seed). Outputs in `theory/runs/agent_regret/`: `states.csv`, `states.npz`, `summary.json`.

`--greedy-iterations 80` runs the local oracle itself as a policy (best candidate at every iteration) and writes
`greedy.json`. The oracle uses the ground truth, so it is a reference for the regret, not a method.

`--condition training` repeats the measurement at the condition the checkpoint was trained at (L = 4 masks, 24
iterations, every iteration analyzed; about 70 s per image) and writes to `theory/runs/agent_regret_training/`.
It uses the masks saved by the training run (`runs/baselines/B12_agentic_selector/operator_masks.pt`, the same
as the unrolled network's): the seeded GPU generator does not reproduce them on another GPU model.

`--deterministic` follows the most likely actions instead of sampled ones (the evaluation mode of the training
run's own report) and writes to a folder with the suffix `_deterministic`. Each state also records `gain_mode`,
the gain of the most likely action, whichever trajectory is followed.

Section 5.4 of the paper (`sections/05c_theory_regret.tex`) and its figure report the training condition. Its
numbers come from three runs, `--images 20 --condition training`, the same with `--deterministic`, and
`--images 5 --condition training --greedy-iterations 24`; `--paper-numbers` then collects every quoted number
in `theory/runs/agent_regret_training/paper_numbers.json` (including the terms of Theorem 1), and `--figure`
draws `agent_regret_training.{pdf,png,svg}` in the same folder (copy the PDF to the paper's `Figures/`): for
each iteration, the gain of the local oracle and the expected gain of the policy, with the regret as the shaded
gap, and the two regrets on a logarithmic axis.
