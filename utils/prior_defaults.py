from __future__ import annotations

import json
import sys
from pathlib import Path

from config.schema import CDPConfig
from blocks.priors import DEFAULT_PRIOR_PORTFOLIO


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR_PARAMS_PATH = ROOT_DIR / "params" / "prior_defaults.json"
PRIOR_PARAM_FIELDS = {
    "prior_strength",
    "prior_every",
    "prior_domain",
    "tv_iters",
    "deep_prior_pretrained",
    "diffusion_backbone",
    "latent_backbone",
    "latent_dim",
    "latent_mid_dim",
    "latent_steps",
    "latent_lr",
    "latent_model_path",
}
CLI_OPTION_TO_FIELD = {
    "--prior-strength": "prior_strength",
    "--prior-every": "prior_every",
    "--prior-domain": "prior_domain",
    "--tv-iters": "tv_iters",
    "--deep-prior-pretrained": "deep_prior_pretrained",
    "--diffusion-backbone": "diffusion_backbone",
    "--latent-backbone": "latent_backbone",
    "--latent-dim": "latent_dim",
    "--latent-mid-dim": "latent_mid_dim",
    "--latent-steps": "latent_steps",
    "--latent-lr": "latent_lr",
    "--latent-model-path": "latent_model_path",
}
VALID_CONFIG_FIELDS = set(CDPConfig.__dataclass_fields__.keys())


def load_prior_defaults(path: str | Path | None = None) -> dict[str, object]:
    config_path = DEFAULT_PRIOR_PARAMS_PATH if path is None else Path(path)
    if not config_path.exists():
        return {"best_prior": DEFAULT_PRIOR_PORTFOLIO[0], "default_demo_priors": DEFAULT_PRIOR_PORTFOLIO, "shared": {}, "priors": {}, "path": config_path.as_posix()}
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["path"] = config_path.as_posix()
    return data


def resolve_prior_names(selected_priors: list[str] | None, defaults: dict[str, object]) -> list[str]:
    best_prior = str(defaults.get("best_prior", DEFAULT_PRIOR_PORTFOLIO[0]))
    default_demo_priors = defaults.get("default_demo_priors", DEFAULT_PRIOR_PORTFOLIO)
    names = list(default_demo_priors) if not selected_priors else list(selected_priors)
    resolved: list[str] = []
    seen: set[str] = set()
    for name in names:
        resolved_name = best_prior if str(name) == "best" else str(name)
        if resolved_name not in seen:
            resolved.append(resolved_name)
            seen.add(resolved_name)
    return resolved


def explicit_prior_cli_fields(argv: list[str] | None = None) -> set[str]:
    tokens = sys.argv[1:] if argv is None else list(argv)
    explicit: set[str] = set()
    for token in tokens:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        field_name = CLI_OPTION_TO_FIELD.get(option)
        if field_name is not None:
            explicit.add(field_name)
    return explicit


def prior_params_for_name(prior_name: str, defaults: dict[str, object], explicit_fields: set[str] | None = None) -> dict[str, object]:
    explicit_fields = set() if explicit_fields is None else set(explicit_fields)
    shared = defaults.get("shared", {})
    priors = defaults.get("priors", {})
    prior_entry = priors.get(prior_name, {})
    prior_params = prior_entry.get("params", prior_entry) if isinstance(prior_entry, dict) else {}

    merged: dict[str, object] = {}
    for source in (shared, prior_params):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            if key in VALID_CONFIG_FIELDS and key in PRIOR_PARAM_FIELDS and key not in explicit_fields:
                merged[key] = value
    return merged
