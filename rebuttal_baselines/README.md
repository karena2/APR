# NeurIPS APR baseline-fairness execution package

This package operationalizes the paired projected RED-CDP prior-off/prior-on
comparison. The full `DiffFPR-CDP adaptation` is now available through a
separate, uniformly instrumented end-to-end runner and a frozen confirmatory
holdout protocol. Its values may be used in a reviewer-facing table only after
the 20-image x 3-seed run passes the strict aggregation gate.

## Frozen banks

- Previously inspected: `validation[0:500]`; excluded from tuning and new
  confirmatory evaluation.
- Tuning: `validation[500:525]` (25 images).
- Untouched holdout: `validation[600:650]` (50 images).
- Measurement seeds: 101, 202, and 303.

The audit stage hashes image contents, source files, manifest, and any available
checkpoints. The holdout stage refuses to run if the manifest, audited sources,
tuning bank, selected checkpoint, or selection record changed after validation.

## Required checkpoints

Place concrete checkpoint files at:

- `weights/rebuttal/ffhq_10m.pt` for the DiffFPR-CDP phase adaptation.
- `weights/rebuttal/drunet_deepinv_gray_finetune_26k.pth` for projected RED-CDP.

Dynamic `download` aliases are not accepted for confirmatory runs because the
actual bytes must be hashed.

Frozen checkpoint hashes:

- DiffFPR `ffhq_10m.pt`:
  `81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa`.
- Projected RED-CDP DRUNet:
  `4e6aacd09e41ae50551efc61da3c7e07844ca8d3795e4cf3bc031d797fc81d08`.

Both checkpoints pass strict state-dictionary loading. DiffFPR-CDP additionally
passed a two-timestep GPU integration smoke test; that smoke test is not an
experimental result and is not used in any table.

## Gate de checkpoints unrolled B8/B9/B10

Los comandos de entrenamiento de una máscara están documentados en
`files/Unrolled_Retraining_Commands_NeurIPS_APR.md`. Cuando el usuario haya
producido los nueve trabajos, ejecutar:

```bash
python rebuttal_baselines/audit_unrolled_retraining.py
```

El holdout queda bloqueado mientras no pasen B8/B9/B10 para seeds 101, 202 y
303. Sólo un gate 9/9 genera `run_unrolled_holdout_commands.sh`; ese script
vuelve a verificar el lock y los hashes antes de ejecutar.

## Postprocesamiento de R2/R3

Después de las corridas confirmatorias:

```bash
python rebuttal_baselines/postprocess_reviewer_tables.py --require-complete
```

El manifest `reviewer_postprocess_manifest.json` precongela rutas, seeds,
bootstrap, grillas de tiempo/\(A/A^H\) y los presupuestos de las celdas R3. Las
filas LaTeX resultantes se escriben en
`files/Reviewer_Ready_Baseline_Values.generated.tex`.

## Filas APR faltantes de R3

```bash
bash rebuttal_baselines/run_r3_apr.sh
```

El script evalúa el checkpoint APR congelado de 30 épocas y una intervención
pareada que reemplaza únicamente las acciones `drunet_legacy` por `none` durante
inferencia. No reentrena la política ni elimina TV u otros bloques. Usa
`validation[600:650]`, las semillas 101/202/303, una máscara de fase uniforme,
30 dB, 600 acciones y batch de evaluación uno. Los valores listos para copiar a
R3 quedan en `rebuttal_baselines/postprocessed/r3_apr_values.md`; las trayectorias
guardan los conteos acumulados y permiten recalcular el presupuesto común sin
repetir la evaluación.

## Baselines clásicos, RAAR y DiffFPR

El runner congelado usa las etapas `audit`, `validate`, `select` y `test`:

```bash
python rebuttal_baselines/run_remaining_baselines.py audit --write-lock
python rebuttal_baselines/run_remaining_baselines.py validate
```

La guía completa, incluyendo RED y los gates globales, está en
`files/Remaining_Baseline_Commands_NeurIPS_APR.md`.

El nuevo sampler completo DiffFPR adaptado a `CDPOperator` puede validarse sin
cargar datos ni pesos mediante:

```bash
bash rebuttal_baselines/run_difffpr_cdp.sh --dry-run
```

Su protocolo y las diferencias inevitables frente al operador Fourier
sobreamuestreado original están documentados en
`blocks/reconstructors/difffpr_cdp/README.md`. No debe confundirse con el B6
histórico de una sola llamada al denoiser.

El holdout confirmatorio completo está congelado en
`difffpr_cdp_20x3_manifest.json`: `validation[600:620]`, semillas 101/202/303,
una máscara uniforme, 30 dB, 1000 pasos DDIM del paper, una actualización RAAR
interna y beta 0.75. El lock ya fue generado. Para previsualizar los tres
comandos sin ejecutar inferencia:

```bash
bash rebuttal_baselines/run_difffpr_cdp_20x3.sh run
```

Para ejecutar las 60 reconstrucciones congeladas:

```bash
bash rebuttal_baselines/run_difffpr_cdp_20x3.sh run --execute
```

Al terminar, validar y producir la tabla Markdown/JSON:

```bash
bash rebuttal_baselines/run_difffpr_cdp_20x3.sh aggregate
```

## Commands

Audit and write the provenance lock:

```bash
python rebuttal_baselines/run_prior_fairness.py audit --write-lock
```

Preview the validation grid:

```bash
python rebuttal_baselines/run_prior_fairness.py validate
```

Execute it only after reviewing the commands:

```bash
python rebuttal_baselines/run_prior_fairness.py validate --execute
```

Select the RED regularization weight using the preregistered rule:

```bash
python rebuttal_baselines/run_prior_fairness.py select
```

Preview paired projected RED-CDP prior-off/prior-on holdout commands:

```bash
python rebuttal_baselines/run_prior_fairness.py test
```

Execute the confirmatory holdout once:

```bash
python rebuttal_baselines/run_prior_fairness.py test --execute
```

## TFPnP quarantine

TFPnP is deliberately absent from the runner. The saved TFPnP report claims a
learned actor/denoiser stack that does not match the active B11A source. It may
return only after the exact generating source is restored and reproduces the
artifact, or after the active implementation is rerun under the explicit label
`TFPnP-style surrogate`.
