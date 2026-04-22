# Documentacion Matematica

Esta carpeta resume la formulacion matematica del framework tal como esta implementado en el codigo actual.

La idea central es resolver un problema de `coded diffraction pattern phase retrieval` sobre una senal compleja `x in C^n`, usando una tuberia modular:

`init -> solver -> likelihood -> prior -> refiner`

## Modelo directo

El operador fisico vive en [core/operator_cdp.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/core/operator_cdp.py:1).

Para cada mascara `l = 1, ..., L`, el framework define

`A_l(x) = s F(D_l x)`

donde:

- `D_l = diag(exp(i phi_l))` es la mascara de fase asociada a la instantanea `l`
- `F` es la FFT 2D centrada y unitaria
- `s = 1 / sqrt(L)` cuando `normalize_operator=True`

Agrupando todas las mascaras:

`A(x) = {A_l(x)}_{l=1}^L`

La medicion ideal es de intensidad:

`y = |A(x)|^2`

y el framework puede agregar AWGN sobre `y` via `snr_db`.

## Objetos intermedios

La API `observe(x, y)` construye:

- `field = A(x)`
- `amplitude = |A(x)|`
- `sqrt_y = sqrt(y)`
- `residual_intensity = |A(x)|^2 - y`
- `residual_amplitude = |A(x)| - sqrt(y)`
- `direction = A(x) / (|A(x)| + eps)`

Con esto, varios bloques trabajan sobre amplitud y otros directamente sobre intensidad.

## Flujo de optimizacion

Una corrida completa hace esto:

1. Construye una inicializacion `x0`.
2. Inicializa un `SolverState`.
3. Aplica `max_iters` pasos del solver.
4. Si el solver soporta hook de prior, aplica el prior cada `prior_every`.
5. Ejecuta un refiner final.
6. Evalua la loss del likelihood y, si hay ground truth, el PSNR de fase global.

## Guias por bloque

- [inits.md](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/inits.md)
- [solvers.md](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/solvers.md)
- [likelihoods.md](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/likelihoods.md)
- [priors.md](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/priors.md)
- [refiners.md](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/refiners.md)

## Nota importante

Esta documentacion describe la matematica implementada, no necesariamente la formulacion mas canonica de cada familia en la literatura. En varios casos el framework usa versiones pragmaticas y simplificadas para integrarlas bien en una arquitectura modular comun.
