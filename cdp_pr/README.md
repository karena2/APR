# `cdp_pr`

Framework modular para experimentos de `coded diffraction pattern phase retrieval` dentro de este repositorio. `cdp_pr` toma una imagen compleja en fase, simula mediciones de intensidad bajo múltiples máscaras aleatorias y reconstruye la señal usando una tubería desacoplada en cinco bloques:

`initializer -> solver -> likelihood -> prior -> refiner`

El objetivo de esta carpeta no es ser solo una colección de scripts, sino una base reproducible para comparar inicializaciones, métodos iterativos, modelos de ruido, priors clásicos o aprendidos y refinadores finales sobre el mismo operador CDP.

## Qué hace el framework

El flujo real de una corrida en `cdp_pr` es este:

1. Carga una muestra del dataset en modo fase compleja usando `utils.get_dataset(...)`.
2. Genera máscaras gaussianas aleatorias y construye el operador `A_l = F D_l`.
3. Mide intensidades `y = |A(x)|^2` con ruido AWGN opcional vía `snr_db`.
4. Produce una estimación inicial con un bloque `init`.
5. Ejecuta un `solver` iterativo.
6. Si el solver lo soporta, aplica un `prior` cada `prior_every` iteraciones.
7. Ejecuta un `refiner` final sobre la solución.
8. Guarda métricas, artefactos visuales y reportes JSON/CSV.

La orquestación ocurre en [experiment.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/experiment.py), y el operador físico está implementado en [core/operator_cdp.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/core/operator_cdp.py).

## Arquitectura

`cdp_pr` está organizado por bloques registrables:

- `blocks/init`: construye `x0` a partir de las mediciones.
- `blocks/solvers`: actualiza la variable principal de reconstrucción.
- `blocks/likelihoods`: define pérdida, gradiente y proximal en el dominio de medición.
- `blocks/priors`: regulariza la reconstrucción en dominio `phase` o `cossin`.
- `blocks/refiners`: mejora la solución final tras el solver.
- `config`: esquema de configuración, defaults y perfiles listos para correr.
- `cli`: entradas de línea de comandos para reconstrucción única, benchmark y tuning.
- `utils`: carga de datos, métricas, exportación de artefactos e integración opcional con `deepinv`.

Cada familia usa un registro (`REGISTRY`) para que cambiar componentes sea solo cuestión de pasar otro nombre por CLI o por `CDPConfig`.

## Componentes disponibles

### Inicializadores

- `spectral`: inicialización espectral clásica con iteraciones de potencia sobre amplitudes.
- `robust_spectral`: variante truncada/robusta que selecciona soporte de mediciones altas y suaviza con filtro gaussiano.
- `null_init`: inicialización basada en el subespacio de mediciones débiles.
- `orthogonality_promoting`: inicialización binaria sobre el complemento de mediciones débiles, inspirada en métodos orthogonality-promoting.

### Solvers

- `ap`: alternating projections en dominio de medición.
- `raar`: variante RAAR con `raar_beta` en `legacy_options`.
- `admm`: solver con variables de consenso en campo y prior; es el único que activa el hook de prior durante la iteración.

### Likelihoods

- `amplitude_l2`: pérdida L2 sobre amplitud `|A(x)|`.
- `poisson`: verosimilitud tipo Poisson sobre intensidad.
- `huber`: versión robusta sobre residuo de amplitud.

### Priors

- `none`: identidad.
- `tv_legacy`: denoising TV canal por canal sobre la representación elegida.
- `drunet_legacy`: prior aprendido con `DRUNet` vía `deepinv`.
- `diffusion`: adaptador a `ADMUNet` de `deepinv`.
- `latent_generator`: proyecta a la variedad de un autoencoder y mezcla con la señal original.

### Refiners

- `none`: no modifica la salida del solver.
- `consensus`: combina `x`, la variable `z` y la variable de campo para obtener una solución de consenso.
- `langevin`: refinamiento iterativo usando gradiente de amplitud más ruido gaussiano opcional.

## Configuración

La configuración vive en [config/schema.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/config/schema.py) como `CDPConfig`. Los grupos de parámetros más importantes son:

- Bloques: `init`, `solver`, `prior`, `likelihood`, `refiner`.
- Física CDP: `image_size`, `num_masks`, `mask_type`, `normalize_operator`.
- Optimización: `max_iters`, `step_size`, `admm_rho`.
- Inicialización robusta: `init_power_iters`, `init_project`, `init_truncated_p`, `init_truncated_kernel_size`, `init_truncated_sigma`, `init_null_frac`, `init_orthogonal_frac`.
  En este repo, `init_orthogonal_frac=0.5` funciona sensiblemente mejor que el valor tipo `1/6` usado en formulaciones gaussianas más ideales.
- Prior: `prior_strength`, `prior_every`, `prior_domain`, `tv_iters`.
- Priors aprendidos: `deep_prior_pretrained`, `diffusion_backbone`, `latent_*`, `latent_model_path`.
- Refinado: `refiner_steps`, `refiner_step_size`, `refiner_noise_std`, `consensus_weight_z`, `consensus_weight_field`.
- Ruido y precisión: `snr_db`, `precision`, `device`, `seed`.
- Datos: `dataset_name`, `split`, `sample_index`, `batch_size`, `data_dir`.
- Salida: `save_dir`.

### Perfiles listos

Los perfiles están en [config/profiles.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/config/profiles.py):

- `fast`: ADMM sin prior, rápido para humo o validación básica.
- `balanced`: ADMM + `tv_legacy` + `consensus`, pensado como preset general.
- `quality`: ADMM + `drunet_legacy`, más costoso pero orientado a calidad.

Cuando usas `--profile`, el perfil sobreescribe la configuración base del CLI.

## Dependencias y supuestos

- `torch` es obligatorio.
- El framework reutiliza utilidades globales del repo, especialmente `utils.get_dataset`, `gen_random_gaussian_masks`, `fft2c`, `ifft2c` y `get_dtypes`.
- `matplotlib` es opcional; si no está instalado, no se generan plots.
- `deepinv` es opcional para el operador y obligatorio si quieres usar los priors `drunet_legacy`, `diffusion` o `latent_generator`.
- Los datos se cargan con `complexify=True`, `force_gray=True` y `phase_mode="signed_pi"`, así que este módulo asume reconstrucción sobre señales complejas de una sola fase.

## Uso rápido

### Reconstrucción de una muestra

```bash
python -m cdp_pr.cli.reconstruct \
  --profile balanced \
  --dataset-name STL10 \
  --split test \
  --sample-index 0 \
  --save-dir ./runs/cdp_pr/example
```

Esto genera, como mínimo:

- `bootstrap_report.json`
- `history.csv`
- `history.png` si `matplotlib` está disponible
- `reconstruction.png` si `matplotlib` está disponible

### Benchmark de varias configuraciones

```bash
python -m cdp_pr.cli.benchmark \
  --profile balanced \
  --suite-preset phase2_official \
  --sample-preset phase2_small \
  --dataset-name STL10 \
  --split test \
  --summary-name phase2_small \
  --save-dir ./runs/cdp_pr/benchmark
```

El benchmark recorre combinaciones de bloques y resume medias por corrida, incluyendo métricas como:

- `mean_init_psnr_db`
- `mean_final_psnr_db`
- `mean_best_psnr_db`
- `mean_final_loss`
- `mean_refined_psnr_db`
- `phase2_score`
- `refined_loss_ratio`
- `phase2_flag`

### Tuning por grid

```bash
python -m cdp_pr.cli.tune \
  --profile balanced \
  --suite-preset phase2_official \
  --sample-preset smoke \
  --tuning-preset phase2_quick \
  --dataset-name STL10 \
  --split test \
  --summary-name tune_phase2 \
  --save-dir ./runs/cdp_pr/tune
```

`tune` toma una configuración base, expande un grid de hiperparámetros y rankea las corridas por `phase2_score` y pérdida refinada.

## CLIs

### `reconstruct`

Entrada principal para una sola muestra. Define el `CDPConfig`, crea el operador, corre `CDPExperiment` y exporta artefactos.

Ejemplo con control explícito:

```bash
python -m cdp_pr.cli.reconstruct \
  --init robust_spectral \
  --solver admm \
  --prior tv_legacy \
  --likelihood amplitude_l2 \
  --refiner consensus \
  --prior-strength 0.02 \
  --admm-rho 0.5 \
  --dataset-name STL10 \
  --split test \
  --sample-index 0 \
  --save-dir ./runs/cdp_pr/manual_run
```

### `benchmark`

Extiende `reconstruct` para evaluar múltiples muestras y múltiples combinaciones de bloques. Además de las opciones base, soporta:

- `--sample-indices ...`
- `--sample-preset smoke|phase2_small|phase2_medium`
- `--suite-preset ...`
- `--compare-inits ...`
- `--compare-solvers ...`
- `--compare-priors ...`
- `--compare-likelihoods ...`
- `--compare-refiners ...`
- `--save-run-artifacts`

Presets de suite disponibles:

- `baseline`
- `learned`
- `likelihoods`
- `solvers`
- `refiners`
- `phase2_official`

Estos presets no solo cambian ejes de comparación; también pueden fijar hiperparámetros como `prior_strength`, `admm_rho` o parámetros del refiner.

### `tune`

Combina comparación entre bloques con búsqueda en grid. Presets de tuning disponibles:

- `admm_core`
- `init_robust`
- `prior_strength`
- `refiner`
- `phase2_quick`

También puedes pasar grids manuales:

```bash
python -m cdp_pr.cli.tune \
  --suite-preset solvers \
  --sample-indices 0 1 2 \
  --grid-admm-rho 0.25 0.5 1.0 \
  --grid-prior-strength 0.0 0.01 0.02 \
  --summary-name rho_vs_prior \
  --save-dir ./runs/cdp_pr/rho_vs_prior
```

## Métricas y artefactos

Durante la corrida se registra un historial en `SolverState.history` con columnas como:

- `iter`
- `loss`
- `psnr`
- `field_residual`
- `prior_residual`
- `field_dual_residual`
- `prior_dual_residual`

El módulo [utils/artifacts.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/utils/artifacts.py) exporta:

- CSV del historial
- gráfico de pérdida y PSNR
- comparación visual `GT / Init / Recon`

En benchmarks y tuning también se escriben resúmenes JSON y CSV con promedios por corrida.

## Uso desde Python

```python
import torch

from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.experiment import CDPExperiment
from cdp_pr.utils.data import load_phase_sample
from utils import gen_random_gaussian_masks, get_dtypes

cfg = CDPConfig(
    init="spectral",
    solver="admm",
    prior="tv_legacy",
    likelihood="amplitude_l2",
    refiner="consensus",
    prior_strength=0.02,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype, cdtype = get_dtypes(cfg.precision)
rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
rng.manual_seed(cfg.seed)

masks = gen_random_gaussian_masks(
    rng=rng,
    n=cfg.image_size,
    snapshots=cfg.num_masks,
    dtype=dtype,
    device=device,
)

operator = CDPOperator(
    masks=masks,
    dtype=dtype,
    cdtype=cdtype,
    device=device,
    normalize=cfg.normalize_operator,
)

x_true, label_name = load_phase_sample(
    dataset_name=cfg.dataset_name,
    data_dir=cfg.data_dir,
    image_size=cfg.image_size,
    split=cfg.split,
    sample_index=cfg.sample_index,
    batch_size=cfg.batch_size,
    cdtype=cdtype,
)

x_true = x_true.to(device=device, dtype=cdtype)
y = operator.measure(x_true, snr_db=cfg.snr_db)

experiment = CDPExperiment(cfg)
x_hat, state = experiment.run(y, operator, x_true=x_true)
```

## Archivos clave

- [experiment.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/experiment.py): orquestación end-to-end.
- [cli/reconstruct.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/cli/reconstruct.py): corrida individual.
- [cli/benchmark.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/cli/benchmark.py): comparación por suites.
- [cli/tune.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/cli/tune.py): búsqueda en grid.
- [core/operator_cdp.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/core/operator_cdp.py): operador físico y API de observación.
- [config/schema.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/cdp_pr/config/schema.py): estructura completa de configuración.

## Verificación mínima

```bash
pytest tests/test_cdp_pr_smoke.py
python -m compileall cdp_pr
```

## Limitaciones actuales

- El operador CDP usa máscaras gaussianas aleatorias; no hay otras familias de máscara expuestas por CLI.
- `step_size` existe en la config, pero los solvers actuales no la usan todos de forma directa.
- `raar_beta` no está expuesto como flag dedicado; hoy entra por `legacy_options`.
- Los priors aprendidos dependen del entorno `deepinv` local y de pesos compatibles.
- El módulo asume datasets accesibles a través de la infraestructura de `utils` del repositorio, no como paquete independiente.
