# CDP PR Phase 1 Release Notes

## Objetivo

Cerrar la primera fase de reconstruccion del framework CDP como una implementacion nueva, modular y utilizable, separada de los scripts de debug originales.

## Alcance entregado

Se agrego un nuevo paquete `cdp_pr/` con:

- configuracion tipada
- operador central CDP
- estado y registry modulares
- inicializadores
- solvers
- likelihoods
- priors
- refiners
- utilidades de datos, metricas y artefactos
- CLIs de reconstruccion, benchmark y tuning

## Componentes implementados

- `init`: `spectral`, `robust_spectral`
- `solver`: `ap`, `raar`, `admm`
- `likelihood`: `amplitude_l2`, `poisson`, `huber`
- `prior`: `none`, `tv_legacy`, `drunet_legacy`, `diffusion`, `latent_generator`
- `refiner`: `none`, `langevin`, `consensus`

## Interfaces de uso

- `python -m cdp_pr.cli.reconstruct`
- `python -m cdp_pr.cli.benchmark`
- `python -m cdp_pr.cli.tune`

## Salidas y artefactos

El framework soporta:

- reportes JSON
- tablas CSV
- historial por iteracion
- figuras de historia
- figuras de reconstruccion
- artefactos por corrida dentro de benchmarks

## Verificacion ejecutada

Validado durante la fase con:

- `python -m compileall cdp_pr`
- smoke sintético end-to-end de `CDPExperiment`
- corridas smoke de `reconstruct`
- corridas smoke de `benchmark`
- corridas smoke de `tune`

Limitacion del entorno:

- `pytest` no estuvo disponible instalado en esta sesion, por eso el smoke test de `tests/test_cdp_pr_smoke.py` se corro via `python`.

## Archivos de cierre

- `cdp_pr/README.md`
- `cdp_pr/PHASE1_CLOSEOUT.md`
- `tests/test_cdp_pr_smoke.py`

## Estado del repo al cierre

Cambios propios de esta fase:

- `cdp_pr/`
- `tests/test_cdp_pr_smoke.py`
- `.gitignore`

Cambio previo no tocado:

- `debug_reconstruction_with_denoiser.py`

## Siguiente fase

La siguiente fase ya no es de reconstruccion base, sino de consolidacion cientifica:

- validar mas fino `admm` contra el PDF
- ampliar benchmarks
- tunear familias de metodos
- fortalecer tests
- consolidar presets oficiales

## Commit sugerido

```text
feat(cdp_pr): add rebuilt modular CDP framework phase 1
```
