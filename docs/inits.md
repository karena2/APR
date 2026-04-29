# Inicializaciones

Las inicializaciones construyen una estimacion `x0` a partir de la medicion `y`.
El portafolio recomendado para el agente, alineado con la revision del PDF, es:

- `truncated_spectral`: default general, espectral ponderada por intensidad y truncada.
- `bregman_spectral`: espectral adaptada a una divergencia estadistica.
- `learned_spectral`: adaptador TorchScript para despliegues calibrados.
- `null_init`: explota mediciones debiles en CDP con mascaras diversas.
- `orthogonality_promoting`: variante mas agresiva de la familia null/orthogonality.
- `robust_spectral`: variante legacy basada en soporte de mediciones fuertes.

En todos los casos:

- se arranca desde un vector aleatorio complejo normalizado
- se usan `init_power_iters` iteraciones
- al final se estima una norma global con `normest = sqrt(mean(y))`
- si `init_project=True`, se proyecta a modulo unidad: `x <- x / (|x| + eps)`

Esa ultima proyeccion es importante porque el framework trabaja principalmente con objetos de fase pura.

## Truncated Spectral

Archivo: [blocks/init/truncated_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/truncated_spectral.py:1)

`truncated_spectral` es ahora el default general. Construye pesos espectrales a partir de la intensidad observada, pero descarta intensidades extremas:

`w_j = y_j 1{ y_j <= alpha mean(y) }`

donde `alpha = init_truncated_spectral_alpha`.

Luego normaliza los pesos por batch para que su media sea 1 y aplica power iterations:

`x_{k+1} = Normalize(A^*(w odot A(x_k)))`

Opcionalmente aplica el filtro gaussiano controlado por `init_truncated_kernel_size` e `init_truncated_sigma`. Si quieres una version mas puramente espectral, usa `--init-truncated-kernel-size 1`.

Uso recomendado: primer intento cuando el agente no tiene metadatos fiables de detector, SNR o clase de objeto.

## Bregman Spectral

Archivo: [blocks/init/bregman_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/bregman_spectral.py:1)

`bregman_spectral` usa una puntuacion de divergencia respecto a la intensidad media del batch. Primero calcula:

`r_j = (y_j + eps) / mean(y)`

y despues una de estas puntuaciones:

- `kl` o `poisson`: `r log(r) - r + 1`
- `itakura_saito`: `r - log(r) - 1`
- `l2`: `0.5 (r - 1)^2`

El parametro `init_bregman_tail` decide que parte del histograma se usa:

- `upper`: mediciones brillantes, default para conteo/Poisson-like
- `lower`: mediciones debiles
- `two_sided`: ambos extremos

Luego `init_bregman_keep_frac` conserva solo las mediciones con mayor puntuacion y `init_bregman_clip_quantile` limita outliers antes de normalizar pesos. La iteracion final es igual a la espectral ponderada:

`x_{k+1} = Normalize(A^*(w_B odot A(x_k)))`

Uso recomendado: cuando el agente ya infirio algo sobre la estadistica del ruido. Por defecto queda en modo `kl` + `upper`, que es el candidato natural para datos Poisson-like.

## Learned Spectral

Archivo: [blocks/init/learned_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/learned_spectral.py:1)

`learned_spectral` carga un modelo TorchScript desde `init_learned_model_path`. No esta en el portafolio por defecto porque requiere entrenamiento/calibracion previa.

El modelo recibe las mediciones con forma `(B, num_masks, N, N)`. `init_learned_input` controla el preprocesamiento:

- `log_intensity`: `log1p(y / mean(y))`, default estable.
- `sqrt_intensity`: raiz cuadrada normalizada.
- `intensity`: intensidad normalizada directa.

La salida del modelo puede ser:

- compleja, con forma compatible con `(B, N*N)` o `(B, N, N)`
- real/imag con dos canales
- fase real con forma `(B, 1, N, N)`, `(B, N, N)` o `(B, N*N)`

Uso recomendado: pipelines repetitivos donde mascara, sensor, longitud de onda y dominio visual sean estables. Si no hay checkpoint calibrado, el agente no debe seleccionarlo.

## Null Initialization

Archivo: [blocks/init/null.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/null.py:1)

Construye un soporte `W` con la fraccion `init_null_frac` de entradas mas pequenas de `y`. La idea es minimizar energia sobre mediciones debiles:

`min_x || W odot A(x) ||^2`

La implementacion hace descenso proyectado:

`x_{k+1} = Normalize(x_k - A^*(W odot A(x_k)))`

Uso recomendado: CDP con varias mascaras diversas, especialmente como primer intento para AP/RAAR.

## Orthogonality Promoting

Archivo: [blocks/init/orthogonality_promoting.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/orthogonality_promoting.py:1)

Comparte la mecanica de `null_init`, pero usa `init_orthogonal_frac` y un paso mas agresivo:

`x_{k+1} = Normalize(x_k - 2 A^*(W odot A(x_k)))`

Uso recomendado: alternativa a `null_init` cuando el agente quiere probar una cuenca distinta usando mediciones debiles.

## Robust Spectral

Archivo: [blocks/init/robust_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/robust_spectral.py:1)

Esta variante legacy selecciona un soporte binario sobre las mediciones mas grandes:

`S_j = 1` si `y_j` esta entre el top `ceil(m / p)`

donde `p = init_robust_truncated_p`.

Luego aplica:

`x_{k+1} = Normalize(A^*(S odot A(x_k)))`

mas el mismo suavizado gaussiano opcional.

Uso recomendado: mantenerlo como baseline experimental o fallback historico, no como default del agente.

## Regla para el agente

- Sin metadatos fiables: `truncated_spectral`.
- Ruido Poisson-like o bajo conteo inferido: `bregman_spectral` con `kl`, `upper`.
- Sistema repetitivo con checkpoint calibrado: `learned_spectral`.
- Muchas mascaras diversas y solver AP/RAAR: probar `null_init` u `orthogonality_promoting`.
- Corridas incrementales de optimizacion de patron: priorizar warm start desde la reconstruccion previa antes de cualquier inicializador frio.

## Tuning

Para tunear solo la calidad de la inicializacion fria, usa `tune.py` con `--suite-preset inits`. Ese preset fija `max_iters=0`, compara el portafolio recomendado sin `learned_spectral` y reporta `mean_init_psnr_db` junto con CSVs por inicializador.

```bash
python tune.py \
  --suite-preset inits \
  --sample-preset phase2_small \
  --tuning-preset init_portfolio_quick \
  --summary-name tune_inits \
  --save-dir ./runs/tune_inits
```
