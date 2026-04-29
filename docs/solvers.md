# Solvers

El portafolio de solvers queda alineado con la recomendacion del PDF para un agente selector en CDP:

- `ap`, `raar`, `hio`: familia de proyecciones alternadas / RAAR-HIO.
- `wirtinger_flow`, `amplitude_flow`: gradiente no convexo diferenciable sobre likelihoods o residuales de amplitud.
- `admm`, `pnp_admm`: ADMM modular para likelihoods con proximal de campo y priors plug-and-play.
- `phasemax`, `convex`: relajacion convexa/no-lifting de referencia basada en anchor.

## AP

Archivo: [blocks/solvers/ap.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/ap.py:1)

`AP` alterna entre consistencia de medicion y modulo unidad del objeto.

## RAAR

Archivo: [blocks/solvers/raar.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/raar.py:1)

`RAAR` usa una proyeccion de medicion inducida por `likelihood.prox_field`, proyeccion de objeto y relajacion `raar_beta`.

## HIO

Archivo: [blocks/solvers/hio.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/hio.py:1)

`HIO` implementa feedback tipo Fienup sobre la proyeccion de medicion y la restriccion de modulo unidad. Su parametro principal es `hio_beta`.

## Wirtinger Flow

Archivo: [blocks/solvers/wirtinger_flow.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/wirtinger_flow.py:1)

`wirtinger_flow` desciende con el gradiente expuesto por el likelihood activo. Es el solver general cuando se quiere diferenciabilidad y registro fino de metricas.

## Amplitude Flow

Archivo: [blocks/solvers/amplitude_flow.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/amplitude_flow.py:1)

`amplitude_flow` implementa un flujo de gradiente no convexo con backtracking usando `likelihood.gradient` y `likelihood.loss`. Con `likelihood=amplitude` recupera el comportamiento de flujo de amplitud; con `robust`, `gaussian` o `poisson_gaussian` sigue el likelihood activo.

## ADMM / PnP-ADMM

Archivo: [blocks/solvers/admm.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/admm.py:1)

`admm` alterna:

1. proximal de likelihood en el campo medido mediante `likelihood.prox_field`
2. retroproyeccion FFT con `operator.field_adjoint`
3. actualizacion dual
4. hook opcional de prior, lo que habilita `pnp_admm`

El parametro principal es `admm_rho`.

## PhaseMax / Convex

Archivo: [blocks/solvers/phasemax.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/phasemax.py:1)

`phasemax` da un modo de referencia no-lifting: avanza en direccion del anchor inicial y aplica la proyeccion/proximal de campo dada por `likelihood.prox_field`. Su parametro principal es `phasemax_step`.
