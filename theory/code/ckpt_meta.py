import json

import torch

p = torch.load(r"C:\Users\usuario\Documents\Agentic-Nonlinear\runs\baselines\B12_agentic_selector\controller.pt",
               map_location="cpu", weights_only=False)
m = p.get("metadata", {})
ac = m.get("agent_config", {})
keys = ("entropy_beta", "discount", "gae_lambda", "ppo_clip", "terminal_weight", "iter_cost", "convergence_weight",
        "reward_type", "normalize_advantages", "target_kl", "value_coef")
print(json.dumps({k: ac[k] for k in ac if k in keys}, indent=1))
print(sorted(m.keys()))
