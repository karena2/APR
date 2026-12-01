| Method | Final PSNR | Time (s) | Calls | PSNR at 410 calls |
|---|---:|---:|---:|---:|
| APR with DRUNet disabled at inference | 37.34 ± 1.04 | 5.304 ± 0.260 | 5965.5 ± 18.5 | 26.83 ± 1.53 |
| Full APR (30-epoch checkpoint) | 37.35 ± 1.04 | 9.796 ± 0.463 | 5965.1 ± 18.3 | 26.84 ± 1.53 |

Paired Full-minus-disabled PSNR: 0.006 dB (95% image-cluster bootstrap CI [0.005, 0.008]).

The ablation disables DRUNet actions in the frozen 30-epoch APR policy at inference; it is not a retrained policy.
