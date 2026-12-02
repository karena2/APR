"""Evaluate a B14.A TFPnP actor trained with L_train snapshots on measurements with a different number of snapshots.

The actor input has L measured-amplitude channels and 2L mask channels (cosine, sine), so an actor trained with
L_train snapshots cannot read L_test != L_train snapshots directly. The test measurements are adapted to the input
layout of the trained actor; the solver always uses the true L_test operator and measurements.

    tile : the L_test amplitude and mask channels are repeated L_train / L_test times (default)
    zero : the missing snapshot channels are filled with zeros

    python baselines/B14A_tfpnp_learned_cross_L.py --train-num-masks 4 --adapt tile -- \
        --num-masks 1 --eval-only --max-samples 500 \
        --checkpoint runs/baselines/B14A_tfpnp_learned_L4/checkpoint.pt --save-dir runs/baselines/B14A_L4train_L1eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import baselines.B14A_tfpnp_learned as b14a  # noqa: E402
from baselines.tfpnp_learned_common import TFPnPActor, observation_channels  # noqa: E402

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--train-num-masks", type=int, required=True)
pre.add_argument("--adapt", choices=["tile", "zero"], default="tile")
own, rest = pre.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]
TRAIN_L, ADAPT = int(own.train_num_masks), own.adapt


class CrossSnapshotActor(TFPnPActor):
    def __init__(self, in_channels: int, action_pack: int, action_range=None):
        self.test_l = (int(in_channels) - 8) // 3
        if ADAPT == "tile" and TRAIN_L % self.test_l:
            raise ValueError("tile adaptation needs L_train to be a multiple of L_test")
        super().__init__(observation_channels(TRAIN_L), action_pack, action_range)

    def _adapt(self, ob: torch.Tensor) -> torch.Tensor:
        l = self.test_l
        variables, b = ob[:, :6], ob[:, 6:6 + l]
        cos, sin, constants = ob[:, 6 + l:6 + 2 * l], ob[:, 6 + 2 * l:6 + 3 * l], ob[:, 6 + 3 * l:]

        def widen(t: torch.Tensor) -> torch.Tensor:
            if ADAPT == "tile":
                return t.repeat(1, TRAIN_L // l, 1, 1)
            pad = torch.zeros(t.shape[0], TRAIN_L - l, *t.shape[2:], dtype=t.dtype, device=t.device)
            return torch.cat((t, pad), dim=1)

        return torch.cat((variables, widen(b), widen(cos), widen(sin), constants), dim=1)

    def forward(self, ob, idx_stop=None, sample_stop=True):
        return super().forward(self._adapt(ob), idx_stop=idx_stop, sample_stop=sample_stop)


_torch_load = torch.load


def _load(*args, **kwargs):
    payload = _torch_load(*args, **kwargs)
    if isinstance(payload, dict) and "actor_args" in payload:
        if int(payload["actor_args"]["num_masks"]) != TRAIN_L:
            raise ValueError(f"checkpoint trained with {payload['actor_args']['num_masks']} masks, expected {TRAIN_L}")
        payload = dict(payload)
        payload["actor_args"] = dict(payload["actor_args"], num_masks=CURRENT_TEST_L)
    return payload


test_parser = b14a.build_parser()
CURRENT_TEST_L = int(test_parser.parse_args(rest).num_masks)
torch.load = _load
b14a.TFPnPActor = CrossSnapshotActor
sys.argv = [sys.argv[0], *rest]
b14a.main()

save_dir = Path(test_parser.parse_args(rest).save_dir)
note = {"train_num_masks": TRAIN_L, "test_num_masks": CURRENT_TEST_L, "adaptation": ADAPT,
        "description": __doc__.strip().splitlines()[0]}
(save_dir / "cross_snapshot.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
