# Refiners

Los refiners actuan una vez termina el solver principal. No cambian la historia iterativa del solver; solo producen una salida final `x_hat`.

## None

Archivo: [blocks/refiners/none.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/refiners/none.py:1)

Es simplemente:

`x_hat = x_final`

## Consensus

Archivo: [blocks/refiners/consensus.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/refiners/consensus.py:1)

Construye varios candidatos y luego los promedia.

### Candidatos

Siempre incluye:

- `x`

Si existe variable prior:

- `z`

Si existe variable de campo:

- `A^*(field)` o `A^*(field - field_dual)`

dependiendo de si hay dual de campo.

### Fusion

La salida es:

`x_hat = [x + w_z z + w_f A^*(u)] / [1 + w_z + w_f]`

usando solo los terminos disponibles.

Si el prior no es `none`, al final vuelve a aplicar:

`x_hat <- P(x_hat)`

Asi, `consensus` funciona como una reconciliacion entre las distintas variables internas del solver, sobre todo en ADMM.

## Langevin

Archivo: [blocks/refiners/langevin.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/refiners/langevin.py:1)

Este refiner hace descenso estocastico sobre la loss de amplitud.

En cada paso:

1. calcula el gradiente
   `g_k = A^*((|A(x_k)| - sqrt(y)) odot direction_k)`
2. agrega ruido gaussiano opcional `xi_k`
3. actualiza:
   `x_{k+1} = x_k - eta g_k + xi_k`

con:

- `eta = refiner_step_size`
- `xi_k ~ N(0, sigma^2 I)` si `refiner_noise_std > 0`

Si el prior no es `none`, despues de cada paso aplica:

`x_{k+1} <- P(x_{k+1})`

En ese sentido, es una dinamica de tipo Langevin simplificada, mas cercana a un refinamiento local estocastico que a un sampler MCMC completo.

## Resumen

- `none`: deja el ultimo iterado tal cual.
- `consensus`: promedia variables internas compatibles.
- `langevin`: refinamiento final por gradiente de amplitud mas ruido opcional.
