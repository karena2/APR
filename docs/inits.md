# Inicializaciones

Las inicializaciones construyen una estimacion `x0` a partir de la medicion `y`.
El portafolio recomendado para el agente, alineado con la revision del PDF, es:

- `truncated_spectral`: default general, espectral ponderada por intensidad y truncada.
- `filtered_spectral`: inicializacion filtrada de baja frecuencia para el B0 basado en Deep Unrolled Single Snapshot PR.
- `bregman_spectral`: espectral adaptada a una divergencia estadistica.
- `null_init`: explota mediciones debiles en CDP con mascaras diversas.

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

## Filtered Spectral

Archivo: [blocks/init/filtered_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/filtered_spectral.py:1)

`filtered_spectral` implementa el nucleo clasico de la inicializacion filtrada descrita en el paper de Deep Unrolled Single Snapshot Phase Retrieval. Selecciona las mediciones de mayor intensidad, aplica iteraciones de potencia y filtra cada iterado con un kernel gaussiano low-pass:

`x_{k+1} = Normalize(G(A^*(W odot A(x_k))))`

En el paper, este filtro se reemplaza dentro de la red por un bloque aprendible `G_theta`. En este repositorio, `filtered_spectral` se mantiene como baseline reproducible de inicializacion fria: no entrena `G_theta`, no aprende la mascara de fase y no ejecuta el refinamiento unrolled.

Uso recomendado: `B0_deep_unrolled_init.py`, especialmente en modo single-snapshot con `num_masks=1`.

## Null Initialization

Archivo: [blocks/init/null.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/null.py:1)

Construye un soporte `W` con la fraccion `init_null_frac` de entradas mas pequenas de `y`. La idea es minimizar energia sobre mediciones debiles:

`min_x || W odot A(x) ||^2`

La implementacion hace descenso proyectado:

`x_{k+1} = Normalize(x_k - A^*(W odot A(x_k)))`

Uso recomendado: CDP con varias mascaras diversas, especialmente como primer intento para AP/RAAR.

## Regla para el agente

- Sin metadatos fiables: `truncated_spectral`.
- Para reproducir el B0 de inicializacion del paper deep-unrolled: `filtered_spectral`.
- Ruido Poisson-like o bajo conteo inferido: `bregman_spectral` con `kl`, `upper`.
- Muchas mascaras diversas y solver AP/RAAR: probar `null_init`.
- Corridas incrementales de optimizacion de patron: priorizar warm start desde la reconstruccion previa antes de cualquier inicializador frio.

## Tuning

Para tunear solo la calidad de la inicializacion fria, usa `tune.py` con `--suite-preset inits`. Ese preset fija `max_iters=0`, compara el portafolio recomendado y reporta `mean_init_psnr_db` junto con CSVs por inicializador.

```bash
python tune.py \
  --suite-preset inits \
  --sample-preset phase2_small \
  --tuning-preset init_portfolio_quick \
  --summary-name tune_inits \
  --save-dir ./runs/tune_inits
```
