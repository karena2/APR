# CDP-PR

Framework modular para `coded diffraction pattern phase retrieval`.

El proyecto toma una imagen compleja en fase, simula mediciones de intensidad bajo multiples mascaras aleatorias y reconstruye la señal con una tuberia desacoplada:

`initializer -> solver -> likelihood -> prior`

## Estructura

- [blocks](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks): inicializadores, solvers, likelihoods y priors.
- [config](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/config): `CDPConfig` y perfiles listos.
- [core](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/core): operador CDP, estado y registro de componentes.
- [utils](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/utils): datos, metricas, artefactos y compatibilidad opcional con `deepinv`.
- [experiment.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/experiment.py): orquestacion end-to-end.
- [reconstruct.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/reconstruct.py): corrida individual.
- [benchmark.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/benchmark.py): comparacion por suites.
- [tune.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/tune.py): busqueda en grid.
- [demos](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/demos): demos para estudiar cada bloque por separado.

## Componentes disponibles

Inicializadores:
- `truncated_spectral`
- `bregman_spectral`
- `learned_spectral`
- `null_init`
- `orthogonality_promoting`
- `robust_spectral`

Recomendacion practica para initializers:
- `truncated_spectral` como default general cuando no hay metadatos fiables.
- `bregman_spectral` cuando el agente ya infirio un regimen estadistico, especialmente Poisson-like.
- `learned_spectral` solo cuando exista un modelo TorchScript entrenado/calibrado para el sensor y dominio.
- `null_init` u `orthogonality_promoting` cuando hay varias mascaras diversas y se quiere explotar mediciones debiles.
- `robust_spectral` queda como variante legacy/experimental basada en soporte de mediciones fuertes.

Solvers:
- `ap`
- `raar`
- `wirtinger_flow`
- `taf`

Likelihoods:
- `amplitude_l2`
- `poisson`
- `huber`

Recomendacion practica:
- `amplitude_l2` como baseline general y default del repo.
- `poisson` cuando quieras un modelo mas fiel a conteo de fotones o bajo conteo.
- `huber` como opcion robusta si aparecen outliers o mediciones degradadas.

Priors:
- `none`
- `tv_legacy`
- `drunet_legacy`
- `diffusion`
- `latent_generator`

## Requisitos

- `torch` es obligatorio.
- `torchvision` se usa para cargar datasets como `STL10`.
- `matplotlib` es opcional, pero necesario para generar figuras.
- `deepinv` solo hace falta si quieres usar `drunet_legacy`, `diffusion` o `latent_generator`.

## Configuracion

La configuracion vive en [config/schema.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/config/schema.py) como `CDPConfig`.

Defaults importantes del estado actual del repo:
- `init="truncated_spectral"` en la configuracion base.
- `likelihood="amplitude_l2"` en la configuracion base.
- Perfil `balanced`: `prior="tv_legacy"` y `likelihood="amplitude_l2"`.
- Perfil `quality`: `prior="drunet_legacy"` y `likelihood="amplitude_l2"`.
- Presets de priors para demos en [params/prior_defaults.json](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/params/prior_defaults.json).
- Parametros de init separados:
  `init_truncated_spectral_alpha` controla `truncated_spectral` y `init_robust_truncated_p` controla `robust_spectral`.
- Parametros de Bregman:
  `init_bregman_divergence`, `init_bregman_tail`, `init_bregman_keep_frac` y `init_bregman_clip_quantile`.
- Parametros de learned init:
  `init_learned_model_path` e `init_learned_input`.

Perfiles disponibles en [config/profiles.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/config/profiles.py):
- `fast`
- `balanced`
- `quality`

## Uso rapido

Reconstruccion individual:

```bash
python reconstruct.py \
  --profile balanced \
  --dataset-name STL10 \
  --split test \
  --sample-index 0 \
  --save-dir ./runs/example
```

Benchmark:

```bash
python benchmark.py \
  --profile balanced \
  --suite-preset phase2_official \
  --sample-preset phase2_small \
  --dataset-name STL10 \
  --split test \
  --summary-name phase2_small \
  --save-dir ./runs/benchmark
```

Tuning:

```bash
python tune.py \
  --profile balanced \
  --suite-preset phase2_official \
  --sample-preset smoke \
  --tuning-preset phase2_quick \
  --dataset-name STL10 \
  --split test \
  --summary-name tune_phase2 \
  --save-dir ./runs/tune
```

Tuning de inicializadores frios:

```bash
python tune.py \
  --suite-preset inits \
  --sample-preset phase2_small \
  --tuning-preset init_portfolio_quick \
  --dataset-name STL10 \
  --split test \
  --summary-name tune_inits \
  --save-dir ./runs/tune_inits
```

## Demos

Comparacion de inicializadores:

```bash
python demos/demo_init.py \
  --dataset-name STL10 \
  --split test \
  --sample-indices 0 1 2 \
  --save-dir ./runs/demo_init
```

Comparacion de solvers:

```bash
python demos/demo_solver.py \
  --dataset-name STL10 \
  --split test \
  --sample-indices 0 1 2 \
  --save-dir ./runs/demo_solver
```

Tambien existen:
- `demos/demo_likelihood.py`
- `demos/demo_prior.py`

Para comparar likelihoods con el baseline principal:

```bash
python demos/demo_likelihood.py \
  --likelihoods amplitude_l2 poisson huber \
  --dataset-name STL10 \
  --split test \
  --sample-indices 0 1 2 \
  --save-dir ./runs/demo_likelihood
```

Para comparar priors con sus presets guardados:

```bash
python demos/demo_prior.py \
  --dataset-name STL10 \
  --split test \
  --sample-indices 0 1 2 \
  --save-dir ./runs/demo_prior
```

Comportamiento actual de `demo_prior`:
- Si no pasas `--priors`, usa la lista `default_demo_priors` definida en `params/prior_defaults.json`.
- Si pasas un prior concreto, carga automaticamente sus hiperparametros afinados desde ese archivo.
- Si pasas `--priors best`, usa el prior indicado en `best_prior`.
- Si ademas pasas flags por CLI como `--prior-strength`, esos valores pisan al preset del archivo.

Presets actuales de priors:
- `default_demo_priors = [none, tv_legacy]`
- `best_prior = none`

## Artefactos

Las corridas guardan JSON, CSV e imagenes cuando aplica, por ejemplo:
- `bootstrap_report.json`
- `history.csv`
- `history.png`
- `reconstruction.png`

Los benchmarks y demos tambien generan resumentes agregados por corrida.

## Documentacion

La documentacion matematica del framework esta en:
- [docs/framework_math.tex](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/framework_math.tex)
- [docs/framework_math.pdf](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/docs/framework_math.pdf)

El PDF fue actualizado para reflejar la configuracion vigente del proyecto, incluyendo la tuberia sin refiners, los likelihoods actuales, los perfiles activos y los presets de priors usados por los demos.

## Nota

El dataset se carga en modo fase compleja monocanal. El operador CDP actual usa mascaras gaussianas aleatorias y ruido AWGN opcional via `snr_db`.
