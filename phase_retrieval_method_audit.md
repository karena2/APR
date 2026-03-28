# Phase Retrieval Method Audit

This note audits the math in `main.py` against the original WF / TWF / TAF / RAF / RWF / ITWF papers, and marks where the current implementation deviates in formula form.

## Scope

Code audited:

- `main.py:63-132` for the sensing model and residual definitions.
- `main.py:156-270` for `wf_gradient`, `twf_gradient`, `taf_gradient`, `raf_gradient`, `rwf_gradient`, `itwf_gradient`.
- `main.py:639-694` and `main.py:697-718` for the actual state update.
- `utils.py:10-12` for the signal model used by the dataset transform.
- `utils.py:101-128` for the evaluation metric.

Primary paper sources:

- WF: Candes, Li, Soltanolkotabi, "Phase Retrieval via Wirtinger Flow: Theory and Algorithms", 2015.
  - https://candes.su.domains/publications/downloads/WirtingerFlow.pdf
- TWF: Chen and Candes, "Solving Random Quadratic Systems of Equations Is Nearly as Easy as Solving Linear Systems", 2017.
  - https://yuxinchen2020.github.io/publications/TruncatedWF.pdf
- TAF: Wang, Giannakis, Eldar, "Solving Systems of Random Quadratic Equations via Truncated Amplitude Flow", 2018.
  - https://gangwg.github.io/TAF/algorithm.html
  - https://arxiv.org/abs/1605.08285
- RAF: Wang, Giannakis, Saad, Chen, "Phase Retrieval via Reweighted Amplitude Flow", 2018.
  - https://gangwg.github.io/papers/tsp2018raf.pdf
- RWF: Zhang, Zhou, Liang, Chi, "A Nonconvex Approach for Phase Retrieval: Reshaped Wirtinger Flow and Incremental Algorithms", 2017.
  - https://jmlr.org/papers/volume18/16-572/16-572.pdf
- ITWF: Kolte and Ozgur, "Phase Retrieval via Incremental Truncated Wirtinger Flow", 2016.
  - https://www.catalyzex.com/paper/phase-retrieval-via-incremental-truncated

## Notation Used Below

Let

- `A(x)` be the masked Fourier forward operator from `main.py:101-106`.
- `A^*(z)` be the backprojection from `main.py:117-123`.
- `u := A(x)`.
- `y := y1`.
- `r_I(x) := |u|^2 - y`.
- `psi := sqrt(max(y,0) + eps)`.
- `r_A(x) := |u| - psi`.
- `sgn_c(u) := u / (|u| + eps)` as used in code.

The code computes these at `main.py:125-130`.

## Universal Deviation Shared By All Methods

All six papers optimize an unconstrained variable `z in C^n` (or `R^n` in the real-valued analyses) and update it directly:

`z_{t+1} = z_t - eta_t g_t`.

Your code does **not** do that. It computes a gradient-like object `g_t` in signal coordinates, but then applies only the phase component:

- `phase_grad = Im(g_t odot conj(x_t))` from `main.py:682`
- `phi_{t+1} = wrap(phi_t - eta * phase_grad)` from `main.py:683`
- `x_{t+1} = exp(j phi_{t+1})` from `main.py:684`

So the actual optimization problem in the repo is

`min_{|x_k| = 1 for all k} L(x)`

on the complex torus, not the unconstrained Euclidean problem solved in WF / TWF / TAF / RAF / RWF / ITWF.

Equivalent statement:

- Paper update: `z_{t+1} = z_t - eta_t g_t`
- Code update: `x_{t+1} = Proj_{|x_k|=1}(x_t - eta_t g_t)` only after first discarding the radial component and keeping the tangent phase direction.

This is the single biggest mathematical mismatch in the whole file.

Two more global mismatches matter for all methods:

1. Initialization

All original methods rely on a special initialization:

- WF: spectral initialization.
- TWF: truncated spectral initialization.
- TAF: orthogonality-promoting initialization.
- RAF: weighted maximal-correlation initialization.
- RWF: its own spectral-type initialization.
- ITWF: stochastic refinement built on TWF-style initialization.

Your tuning workflow explicitly disabled initialization, and the phase solvers default to

`x_0 = 1`

because `phi = 0` at `main.py:658-660` and `main.py:714-716`.

2. Measurement model

Most of the proofs in these papers assume i.i.d. Gaussian sensing vectors `a_i`.
Your code uses structured coded diffraction:

`A(x) = { F(D_s x) }_{s=1}^S`

from `main.py:80-87`, `main.py:101-106`.

That does not automatically invalidate the algorithms, but it does invalidate a direct transfer of their Gaussian-sensing convergence theory and their exact truncation thresholds.

## WF

### Paper

WF minimizes the intensity least-squares objective

`L_WF(z) = (1 / (4m)) sum_i (|a_i^* z|^2 - y_i)^2`

and applies

`z_{t+1} = z_t - mu_t grad L_WF(z_t)`.

Up to constant factors, the gradient is

`grad L_WF(z) proportional to sum_i (|a_i^* z|^2 - y_i) a_i a_i^* z`

or, in operator form,

`g_WF(z) proportional to A^*( (|A z|^2 - y) odot A z )`.

### Code

From `main.py:156-166`:

`g_code(x) = A^*( r_I(x) odot A x )`.

### Deviation

For WF itself, the raw gradient form is basically correct up to constants and normalization, but the algorithm still deviates in four ways:

1. Constrained update instead of unconstrained WF:

`z_{t+1} = z_t - eta g_t`

is replaced by

`x_{t+1} = exp(j wrap(angle(x_t) - eta Im(g_t odot conj(x_t))))`.

2. No spectral initialization.

3. Structured masked-Fourier sensing instead of Gaussian vectors.

4. `A^*` includes averaging over masks in `main.py:123`, so the exact scale is

`A^*_{code} = (1 / S) A^*_{stacked}`

which changes the effective step size. This is not a fatal bug, but it is not the paper normalization.

## TWF

### Paper

TWF does **not** use the WF quartic loss in the gradient loop. It uses a truncated gradient for a Poisson-type objective. In the paper, the complex-valued truncated gradient is

`g_TWF(z) = sum_i 2 * ((y_i - |a_i^* z|^2) / (a_i^* z)) * a_i * 1_{E1^i(z) cap E2^i(z)}`

with two trimming events:

- `E1^i(z) = { alpha_z^lb <= |a_i^* z| / ||z|| <= alpha_z^ub }`
- `E2^i(z) = { |y_i - |a_i^* z|^2| <= (alpha_h / m) || y - A(zz^*) ||_1 * |a_i^* z| / ||z|| }`

So TWF is a doubly trimmed Poisson-gradient method.

### Code

From `main.py:169-182`:

- `tau = alpha * mean(|r_I|)`
- `mask = 1_{ |r_I| <= tau }`
- `g_code(x) = A^*( mask odot r_I(x) odot A x )`

### Deviation

This is a major deviation, not a minor implementation detail.

1. Wrong underlying gradient family.

Paper TWF:

`g_TWF(z) proportional to A^*( ((|A z|^2 - y) / conj(A z)) odot 1_{E1 cap E2} )`

Code TWF:

`g_code(x) = A^*( (|A x|^2 - y) odot A x odot mask )`

The paper divides by the field; the code multiplies by the field. Those are gradients of different losses.

2. Wrong truncation rule.

Paper TWF keeps samples satisfying both a field-magnitude test and a residual test tied to `|| y - A(zz^*) ||_1`.

Code TWF uses only

`|r_I| <= alpha * mean(|r_I|)`.

That is not equivalent to `E1 cap E2`.

3. Same global deviations:

- phase-only torus update,
- no truncated-spectral initialization,
- masked Fourier instead of Gaussian sensing.

Conclusion: your `twf_gradient` is mathematically closer to "WF gradient with a residual clip" than to the TWF algorithm in the paper.

## TAF

### Paper

TAF minimizes the amplitude loss and uses truncated generalized-gradient iterations:

`L_TAF(z) = (1 / (2m)) sum_i (|a_i^* z| - psi_i)^2`

with component gradient

`partial ell_i(z) = (a_i^* z - psi_i * a_i^* z / |a_i^* z|) a_i`

and truncation set

`I_{t+1} = { i : |a_i^* z_t| / psi_i >= 1 / (1 + gamma) }`.

Hence the update is

`z_{t+1} = z_t - (mu_t / m) sum_{i in I_{t+1}} (a_i^* z_t - psi_i * a_i^* z_t / |a_i^* z_t|) a_i`.

### Code

From `main.py:201-214`:

- `mask = 1_{ |u| >= alpha * psi }`
- `direction = u / (|u| + eps)`
- `g_code(x) = A^*( mask odot (|u| - psi) odot direction )`

### Deviation

This one is the closest to the original paper.

Ignoring constants, `A^*( (|u| - psi) odot u / |u| )` is the amplitude-loss gradient. Also,

`|u| >= alpha * psi`

matches the TAF rule if one identifies

`alpha = 1 / (1 + gamma)`.

The real deviations are:

1. The paper updates unconstrained `z`; the code updates only phase on `|x_k| = 1`.

2. The paper uses orthogonality-promoting initialization; the code can start from `x_0 = 1`.

3. The paper theory is for Gaussian sensing vectors; the code uses masked Fourier.

4. The code adds `eps` inside `u / (|u| + eps)`, which is a numerically sensible smoothing but not the exact generalized gradient.

So `taf_gradient` is a recognizable phase-only adaptation of TAF, but still not the original algorithm.

## RAF

### Paper

RAF also works with the amplitude loss, but replaces hard rejection with adaptive reweighting:

`z_{t+1} = z_t - mu_t * g_RAF(z_t)`

where

`g_RAF(z) = (1 / m) sum_i w_i(z) * partial ell_i(z)`

and

`w_i(z) = 1 / (1 + beta_i / (|a_i^* z| / |a_i^* x|))`

which is equivalently

`w_i(z) = |a_i^* z| / (|a_i^* z| + beta_i * psi_i)`.

The paper explicitly emphasizes that weighted gradients from almost all data are used, rather than hard truncating them out as in TAF.

### Code

From `main.py:217-230`:

- `mask = 1_{ |u| >= alpha * psi }`
- `weights = |u| / (|u| + beta)`
- `g_code(x) = A^*( mask odot weights odot (|u| - psi) odot u / (|u| + eps) )`

### Deviation

This is a strong deviation from RAF in two separate places.

1. Wrong weight formula.

Paper RAF:

`w_i = |u_i| / (|u_i| + beta_i * psi_i)`

Code RAF:

`w_i_code = |u_i| / (|u_i| + beta)`

The factor `psi_i = sqrt(y_i)` is missing from the denominator, so the weight no longer scales with the observed amplitude. This materially changes the method.

2. Extra TAF-style hard mask that RAF was designed to avoid.

Paper RAF:

`g_RAF(z) = (1 / m) sum_i w_i(z) partial ell_i(z)`

Code RAF:

`g_code(x) = A^*( 1_{|u| >= alpha psi} odot w_code odot ... )`

So your code is really

"TAF-style truncation + simplified RAF-style weight"

not the RAF update in the paper.

3. Same global deviations:

- phase-only torus update,
- no weighted maximal-correlation initialization,
- masked Fourier instead of Gaussian sensing.

If you want the function name to be mathematically honest, `raf_gradient` should be described as a hybrid TAF/RAF heuristic, not paper RAF.

## RWF

### Paper

Here RWF means **Reshaped Wirtinger Flow**, not reweighted WF.

The paper defines the magnitude-loss objective

`L_RWF(z) = (1 / (2m)) sum_i (|a_i^* z| - y_i)^2`

with gradient

`g_RWF(z) = (1 / m) sum_i (a_i^* z - y_i * sgn(a_i^* z)) a_i`

where `sgn(0) = 0`.

Equivalently,

`g_RWF(z) proportional to A^*( (|A z| - y) odot sgn_c(A z) )`

when the measurements are amplitudes.

### Code

From `main.py:234-247`:

- `r = |u|^2 - y`
- `smooth_sign = r / sqrt(r^2 + eps^2)`
- `rho_prime = r + 0.5 * eps * smooth_sign`
- `g_code(x) = A^*( rho_prime odot u )`

### Deviation

This is not Reshaped Wirtinger Flow.

1. Wrong residual domain.

Paper RWF uses amplitude residuals:

`|u| - y`  or `|u| - psi`

depending on the paper's notation.

Code uses intensity residuals:

`|u|^2 - y`.

2. Wrong gradient structure.

Paper RWF:

`g_RWF(z) proportional to A^*( (|u| - psi) odot u / |u| )`

Code:

`g_code(x) = A^*( rho_prime(|u|^2 - y) odot u )`

The code multiplies by `u` and uses a smoothed intensity penalty derivative `rho_prime`; the paper uses amplitude mismatch times complex sign.

3. Different objective altogether.

Your code corresponds approximately to minimizing a smoothed intensity-loss of the form

`sum_i rho(|u_i|^2 - y_i)`

with

`rho'(r) = r + 0.5 * eps * r / sqrt(r^2 + eps^2)`.

That is a different optimization problem than Reshaped Wirtinger Flow.

4. Same global deviations:

- phase-only torus update,
- different initialization,
- different sensing model.

Conclusion: `rwf_gradient` is misnamed relative to the literature. It is not paper RWF.

## ITWF

### Paper

ITWF is the **incremental / stochastic** version of TWF. The essential idea is:

- sample one measurement or a small random mini-batch at iteration `t`,
- apply a TWF-style truncated gradient estimator built only from that sample or mini-batch,
- update immediately.

In formula form, the paper family is of the form

`z_{t+1} = z_t - eta_t * g_t`

where

`g_t = grad ell_tr(z_t ; B_t)`

and `B_t` is a small randomly sampled subset of indices. The defining property of ITWF is that it is **incremental in sampled measurements**, not full-batch with elementwise dropout.

### Code

From `main.py:250-270`:

- build the full residual tensor `r_I`
- compute a full-batch threshold `tau = alpha * mean(|r_I|)`
- keep entries with `|r_I| <= tau`
- independently Bernoulli-thin every retained residual entry:

`stoch = 1_{U < p} / p`

- then use

`g_code(x) = A^*( trunc odot stoch odot r_I(x) odot A x )`.

### Deviation

This is not the ITWF update from the paper.

1. Not incremental.

Paper ITWF samples indices `B_t` first and builds a stochastic gradient from those sampled measurements.

Code ITWF forms the entire full-batch residual tensor first and only then applies an elementwise Bernoulli mask. That is a different stochastic operator:

`g_paper(z_t) = grad ell_tr(z_t ; sampled data only)`

versus

`g_code(x_t) = A^*( (full residual tensor) odot random Bernoulli mask )`.

2. Same TWF mismatch inherited from the codebase.

Even before stochasticity, the code uses the WF-style intensity gradient

`A^*( r_I odot A x )`

with a simple residual threshold, not the paper TWF Poisson gradient with the `E1 cap E2` trimming rule.

3. Same global deviations:

- phase-only torus update,
- no TWF-style initialization,
- masked Fourier instead of Gaussian sensing.

So the current `itwf_gradient` is best described as "Bernoulli-thinned clipped WF" rather than ITWF in the paper sense.

## Additional Modeling Mismatches Outside the Gradient Loop

### Signal model

At `utils.py:10-12`, the dataset is converted as

`x_true = exp(j * img)`

so the phase lies in `[0, 1]` radians if `img in [0,1]`.

This is a very specific phase-only signal class. The original PR papers do not analyze this constrained signal model.

### Metric scaling

At `utils.py:125-128`, phase PSNR uses peak value `pi`:

`PSNR = 10 log10(pi^2 / MSE_phase)`.

Because the true phase range in your synthetic data is only about `1` radian, this PSNR number is more generous than a metric normalized to the actual signal range.

### Noise model

At `main.py:115`, noise is added directly to intensity measurements. Several theory sections in the classical papers focus on noiseless data or noise models matched to the objective being minimized. Your code uses additive intensity noise regardless of method.

## Forward Model Comparison

The cleanest way to compare the current repo with the classical papers is the table below.

| Aspect | Current repo | Classical WF / TWF / TAF / RAF / RWF / ITWF papers | Consequence |
|---|---|---|---|
| Unknown signal | `x = exp(j phi)` with `|x_n| = 1` from `main.py:658-684` and `utils.py:10-12` | `z in C^n` or `R^n`, unconstrained | The papers optimize in Euclidean space; the repo optimizes on the unit-modulus torus. |
| Linear sensing map | `u_s = F(D_s x)` with phase masks `D_s` from `main.py:72`, `main.py:101-106` | `u_i = a_i^* z` with i.i.d. random sensing vectors `a_i` | Your operator is structured coded diffraction, not dense Gaussian sensing. |
| Observation model | `y_{s,k} = |u_{s,k}|^2 + eta_{s,k}` from `main.py:108-115` | `y_i = |a_i^* z|^2` or `psi_i = |a_i^* z|` | Same quadratic nonlinearity in spirit, but different operator ensemble and often different noise assumptions. |
| Equivalent stacked form | `y = |A x|^2 + eta`, with `A = [F D_1; ...; F D_S]` | `y = |A_paper z|^2`, with `A_paper` having random rows `a_i^*` | At the abstract level your model is still phase retrieval, but not the paper sensing model. |
| Individual sensing vectors | `a_{s,k}^* = e_k^* F D_s` | `a_i ~ N(0, I)` or `CN(0, I)` in the standard theory | The proofs and thresholds from the papers do not transfer directly. |
| Measurements used by the loss | Intensity `y` is always formed; amplitude `sqrt(y)` is derived afterward in `main.py:129-130` | WF / TWF / ITWF are usually written with intensity; TAF / RAF / RWF use amplitude formulations | Some of your named methods are being driven by a measurement representation different from the one used in the original derivation. |
| State update | `phi <- phi - eta Im(g odot conj(x))`, then `x <- exp(j phi)` from `main.py:682-684` | `z <- z - eta g` | Even when the raw gradient formula resembles the paper, the actual algorithm is different. |
| Initialization | Default `x_0 = 1` if no init is supplied | Spectral, truncated spectral, orthogonality-promoting, or weighted spectral init depending on the method | The methods are being run outside the regime where the published guarantees apply. |

Two formulas summarize the comparison.

Current repo:

`u_s = F(D_s x),  y_{s,k} = |u_{s,k}|^2 + eta_{s,k},  x = exp(j phi)`.

Classical paper model:

`u_i = a_i^* z,  y_i = |u_i|^2  or  psi_i = |u_i|,  z in C^n`.

So the honest statement is:

- your current forward model is a **phase-only coded diffraction model**, and
- the classical methods were proposed mainly for **unconstrained random-vector phase retrieval**.

The repo model can still be written in the paper notation by defining

`a_{s,k}^* := e_k^* F D_s`,

so that

`y_{s,k} = |a_{s,k}^* x|^2 + eta_{s,k}`.

This is why the code is not completely unrelated to WF / TWF / TAF / RAF / RWF / ITWF. It is a structured special case of quadratic phase retrieval. But it is not the sensing model for which those methods and their proofs were originally designed.

## Bottom Line

If we classify each function by mathematical fidelity to the named paper:

- `wf_gradient`: recognizable WF gradient, but the overall algorithm is still not paper WF because of the phase-only projected update and no spectral initialization.
- `twf_gradient`: not paper TWF; wrong objective family and wrong trimming rule.
- `taf_gradient`: closest to the paper, but still adapted to a phase-only constrained manifold and no paper initialization.
- `raf_gradient`: not paper RAF; missing the `psi_i` factor in the weight and adds a hard truncation that RAF was designed to replace.
- `rwf_gradient`: not paper RWF at all; it is a different smoothed intensity-loss method.
- `itwf_gradient`: not paper ITWF; it is full-batch clipped WF with Bernoulli thinning, not an incremental TWF update.

## Practical Consequence

This explains why tuning all methods may still produce very similar plateaus:

- several methods are not actually the literature algorithms they are named after,
- all of them are forced through the same phase-only torus update,
- all of them run without the paper initializations that create the local basin where the proofs apply.

If you want a paper-faithful benchmark, the first fix is not more tuning. The first fix is to decide whether you want:

1. a faithful reproduction of WF / TWF / TAF / RAF / RWF / ITWF as published, or
2. a new family of phase-only projected variants inspired by those methods.

Those are different research projects and should not be evaluated under the same method names.

## What Can Be Unified Safely

Your intuition is partly correct, but only after separating three layers:

1. the sensing operator `A`,
2. the measurement loss,
3. the variable parameterization.

If this separation is done cleanly, then Gaussian sensing and coded diffraction can share the same algorithm template.

### Correct part of the intuition

All these models can be written as

`y = |A(x)|^2 + noise`.

So yes, one can write a **single operator-based framework** in which:

- Gaussian sensing uses random rows `a_i^*`,
- coded diffraction uses masked Fourier rows `f_k^* D_s^*`,
- the loss is chosen independently as intensity, amplitude, Poisson, or robust.

In that sense, the methods are modular.

### Incorrect part of the intuition

Changing the gradient does **not** make the Fourier sensing model "the same as Gaussian".

What changes is only the abstract notation:

- Gaussian model: `u_i = a_i^* z`,
- coded diffraction model: `u_{s,k} = f_k^* D_s^* x`.

The sensing ensemble is still different, so:

- proofs do not automatically transfer,
- truncation thresholds from Gaussian papers are not automatically correct,
- initializations derived for Gaussian rows are not automatically optimal.

This is not a small caveat. The coded diffraction paper by Candes, Li, and Soltanolkotabi explicitly points out that coded diffraction is mathematically different from the Gaussian model because the measurements are much more structured.

### The right scientific statement

The right scientific statement is:

- Gaussian and coded diffraction are **different physics operators** inside the same abstract phase-retrieval model `y = |A(x)|^2`.

That is the mathematically correct unification.

## Phase-Only Image Parameterization

If your real object is an image `phi` in a normal range, and you embed it as

`x(phi) = exp(j * s * phi)`,

then you are **not** treating the image itself as a generic complex wavefield.
You are solving a latent-variable problem:

`min_phi L( exp(j * s * phi) )`.

This is mathematically valid, but it changes the problem class.

### What is actually recovered

You recover `x = exp(j * s * phi)` up to a global phase factor:

`x_hat = exp(j alpha) x_true`.

Therefore the latent image is only identified up to an additive constant:

`phi_hat = phi_true + alpha / s`

modulo `2 pi / s`.

So the answer to "we found x, isn't it?" is:

- yes, you recover `x` up to global phase,
- but if `x = exp(j * s * phi)`, then `phi` is only recovered up to an additive offset.

This is why your evaluation uses global-phase alignment.

### Scientifically correct interpretation

If you want to keep this model, then the object should be described as:

- a real image `phi`,
- embedded into the unit circle by `x(phi) = exp(j * s * phi)`,
- observed through phaseless measurements `y = |A(x(phi))|^2`.

That is consistent. It just should not be called the original WF / TWF / TAF / RAF / RWF / ITWF problem.

## Shared Raw Data, Different Losses

The same detector data can indeed drive different methods.

Let

- `y = |u|^2` be the measured intensity,
- `psi = sqrt(y)` be the derived amplitude.

Then from the same raw data, one may define:

- intensity least-squares:
  `L_I(x) = (1/2) || |A x|^2 - y ||^2`
- amplitude least-squares:
  `L_A(x) = (1/2) || |A x| - psi ||^2`
- Poisson-type loss:
  `L_P(x) = sum_i ( |u_i|^2 - y_i log(|u_i|^2 + eps) )`

So yes, the **same measurements** can feed several method families.

But there is an important distinction:

- in the noiseless case, these losses share the same feasible set `|A x|^2 = y`,
- in the noisy case, they are different estimators and generally have different minimizers.

So it is mathematically correct to switch methods on the same measurements, but it is **not** correct to say the methods are equivalent.

## Operator Formulas That Work For Gaussian And Fourier

Let

- `u = A(x)`,
- `psi = sqrt(y + eps)`,
- `sgn_c(u) = u / (|u| + eps)`.

Then the detector-plane residual can be written first, and only afterwards pulled back with `A^*`.

### Intensity loss / WF-style base gradient

`q_I(u, y) = (|u|^2 - y) odot u`

`g_x = A^*( q_I(u, y) )`

### Amplitude loss / AF-TAF-RAF-RWF-style base gradient

`q_A(u, y) = (|u| - psi) odot sgn_c(u)`

`g_x = A^*( q_A(u, y) )`

### Poisson / TWF-style base gradient

`q_P(u, y) = ((|u|^2 - y) / (conj(u) + eps))`

`g_x = A^*( q_P(u, y) )`

Then method-specific logic acts on `q`:

- TAF: multiply by a truncation mask,
- RAF: multiply by adaptive weights,
- TWF: multiply by paper-consistent trimming indicators,
- ITWF: evaluate this only on sampled detector indices.

This decomposition is the clean way to make the code modular.

## Pullback To A Phase-Only Latent Image

If `x(phi) = exp(j * s * phi)`, then the detector-gradient `g_x` must be converted into a gradient on `phi`.

By the chain rule, the latent-image gradient is proportional to

`g_phi proportional to s * Im( conj(x) odot g_x )`.

So the mathematically correct structure is:

1. compute `u = A(x(phi))`,
2. compute detector-plane residual `q(u, y)`,
3. compute signal gradient `g_x = A^*(q)`,
4. pull back to image coordinates with `g_phi proportional to s * Im(conj(x) odot g_x)`,
5. update `phi`.

This is the correct way to combine Fourier sensing with a phase-only image parameterization.

## How To Make Fourier "Gaussian-Like" Without Pretending It Is Gaussian

You cannot turn Fourier sensing into Gaussian sensing by changing the gradient.

What you **can** do is normalize the coded diffraction operator so that it is isotropic:

`A_CDP = (1 / sqrt(S)) [ F D_1 ; ... ; F D_S ]`.

For unit-modulus masks and unitary FFTs,

`A_CDP^* A_CDP = I`.

This is the coded-diffraction analogue of a normalized random sensing matrix with `E[A^* A] = I`.

This helps because:

- step sizes become comparable across methods,
- spectral initializations become cleaner,
- the geometry is closer to the isotropic setups used in theory.

Your current code partly hides this normalization by averaging in `backproject`, but it is better to make it explicit at the operator level.

## What Should Be Changed In The Code

If the goal is a modular and scientifically correct benchmark, the code should be reorganized into four pieces.

### 1. Physics operator

Create interchangeable operators:

- `GaussianOperator`
- `CodedDiffractionOperator`

Each should expose:

- `forward(x)`,
- `adjoint(z)`,
- `sample_indices(...)` for stochastic methods such as ITWF,
- an explicit normalization convention.

### 2. Variable model

Create interchangeable signal parameterizations:

- `UnconstrainedComplexVariable`
- `PhaseOnlyImageVariable`

The phase-only version should expose:

- `signal(phi) = exp(j * s * phi)`,
- `pullback_grad(phi, g_x)`.

### 3. Loss / detector gradient

Create interchangeable detector-gradient modules:

- `IntensityLS`
- `AmplitudeLS`
- `PoissonNLL`
- `RobustIntensity`

Each should implement:

- `detector_gradient(u, y, cfg) -> q`.

### 4. Method wrapper

Methods should then be small wrappers over the detector gradient:

- `WF` = intensity detector gradient + Euclidean update
- `WF-Phase` = intensity detector gradient + phase pullback update
- `TAF` = amplitude detector gradient + TAF truncation
- `RAF` = amplitude detector gradient + RAF weights
- `TWF` = Poisson detector gradient + TWF trimming
- `ITWF` = sampled Poisson detector gradient + TWF trimming

This naming matters.

If you keep `x = exp(j phi)`, the honest names are things like:

- `WF-phase`
- `TAF-phase`
- `RAF-phase`
- `TWF-phase`

not the original paper names without qualification.

## What I Can Change Next

I can make this possible in the repo by doing the following refactor:

1. replace the current sensing class with an explicit normalized operator interface,
2. separate detector-gradient formulas from the phase-only update,
3. implement faithful operator-form gradients for WF / TAF / RAF / RWF / TWF / ITWF,
4. keep two update modes:
   - unconstrained complex update for paper-faithful runs,
   - phase-only latent-image update for your image-embedded model,
5. rename the phase-only variants so the benchmark is scientifically honest.

That would let you run:

- paper-style Gaussian benchmarks,
- paper-style coded-diffraction operator variants,
- phase-only image variants,

all from the same modular codebase without mixing the assumptions.
