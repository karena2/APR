# Benchmark Comparison

- Left: `Gaussian Classic Suite`
  Source: `/tmp/review_suite_gaussian_subset/suite_full_test_summary.csv`
- Right: `Coded Diffraction Review`
  Source: `/tmp/review_benchmark_cdi32_clean/full_test_summary.csv`
- Left notes: 2 random Gaussian problems, oversampling=6, full-test aggregated
- Right notes: camera 32x32, 6 masks, SNR=inf, full-test aggregated

## Shared Methods

| Method | Left PSNR (dB) | Right PSNR (dB) | Delta PSNR | Left Rel. Error | Right Rel. Error | Delta Rel. Error |
|---|---:|---:|---:|---:|---:|---:|
| reshaped-wf | 67.2057 | 4.0006 | +63.2051 | 0.000993 | 0.973030 | -0.972037 |
| twf | 46.0638 | 3.8264 | +42.2375 | 0.009449 | 0.992751 | -0.983302 |
| wf | 18.0081 | 3.8159 | +14.1922 | 0.290518 | 0.993955 | -0.703436 |
| taf | 11.5716 | 3.8207 | +7.7509 | 0.664450 | 0.993405 | -0.328955 |

## Right Only

- `itwf`
- `median-twf`
- `raf`

## Takeaways

- Best shared method on `Gaussian Classic Suite`: `reshaped-wf` with `67.2057 dB`.
- Best shared method on `Coded Diffraction Review`: `reshaped-wf` with `4.0006 dB`.