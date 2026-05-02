# Agent

This package implements the CDP agentic selector for the current repository.

The agent is separate from the older DeepInv deblurring selector in `algorithms.py`.
It targets the repository block API:

- solvers from `blocks.solvers`
- likelihoods from `blocks.likelihoods`
- priors from `blocks.priors`

Main files:

- `controller.py`: PPO/GAE controller with categorical heads for block choices and Beta heads for continuous hyperparameters.
- `switcher.py`: CDP reconstruction loop that applies the selected solver, likelihood, prior, and hyperparameters.
- `runner.py`: runnable B11-style training/evaluation entrypoint using the current baseline dataset and reporting utilities.

Quick smoke run:

```bash
python -m Agent.runner --device cpu --image-size 32 --max-samples 1 --max-train-samples 1 --train-epochs 1 --max-iters 2 --no-save-figures
```
