# Baseline Papers

This folder stores papers matched to the paper-backed baselines currently
present in `baselines/`.

The active PDF set is B0--B11:

- `B0_deep_unrolled_init.pdf`
- `B1_null_ap.pdf`
- `B2_twf.pdf`
- `B3_raf.pdf`
- `B4_robust_tv.pdf`
- `B5_phasemax.pdf`
- `B6_difffpr.pdf`
- `B7_on_red.pdf`
- `B8_unrolled_raf.pdf`
- `B9_unrolled_mask_pr.pdf`
- `B10_hionet_ap.pdf`
- `B11_tfpnp.pdf`

Older papers that do not correspond to an active baseline live in
`papers/archive/`.

Downloaded PDFs are stored here when an open or direct source is available.
For papers that are paywalled or do not expose a stable open PDF, the
`papers/manifest.csv` file records the official page or DOI instead.

Several active baselines are A/B pairs. The A and B files share the same paper;
the B companion generally swaps in the Bregman spectral initializer while
keeping the paper-aligned solver family fixed. `B12_agentic_selector.py` is an
agentic selector and is intentionally not part of this paper-backed fixed suite.
