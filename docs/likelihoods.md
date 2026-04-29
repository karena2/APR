# Likelihoods

Los likelihoods activos siguen el top 4 recomendado para el regimen gaussiano del proyecto:

- `amplitude`
- `robust`
- `gaussian`
- `poisson_gaussian`

Cada likelihood define tres objetos:

- una loss `L(x; y)`
- su gradiente respecto a `x`
- un proximal en el dominio de campo `u = A(x)`

## Amplitude

Archivo: [blocks/likelihoods/amplitude.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/amplitude.py:1)

Loss de amplitud:

`L(x) = 0.5 * mean((|A(x)| - sqrt(y))^2)`

Es el default pragmatico cuando no hay metadatos fiables del detector.

## Robust

Archivo: [blocks/likelihoods/robust.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/robust.py:1)

Familia LAD/Huber sobre residuo de amplitud:

`r = |A(x)| - sqrt(y)`

Control:

- `robust_loss=huber`: Huber suave con umbral `robust_delta`.
- `robust_loss=lad`: desviacion absoluta para outliers mas agresivos.

Es el modo especializado para hot pixels, saturacion, outliers dispersos o datos parcialmente corruptos.

## Gaussian

Archivo: [blocks/likelihoods/gaussian.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/gaussian.py:1)

Least-squares sobre intensidad para el modelo gaussiano homogeneo:

`L(x) = 0.5 * mean((|A(x)|^2 - y)^2) / gaussian_noise_var`

Control:

- `gaussian_noise_var`: varianza usada para escalar la NLL gaussiana.
- `gaussian_prox_iters`: iteraciones internas para el proximal de campo.

Es el baseline estadisticamente directo cuando se asume `y = |A(x)|^2 + ruido gaussiano`.

## Poisson-Gaussian

Archivo: [blocks/likelihoods/poisson_gaussian.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/poisson_gaussian.py:1)

Modelo mixto aproximado con varianza dependiente de la intensidad:

`L(x) = mean(0.5 * (I + b - y)^2 / (I + b + sigma_r^2) + 0.5 * log(I + b + sigma_r^2))`

donde `I = |A(x)|^2`, `b = poisson_gaussian_background` y `sigma_r^2 = poisson_gaussian_read_noise_var`.

Es la opcion para readout noise, dark frames o valores negativos tras sustraccion de fondo.

## Poisson especializado

Archivo: [blocks/likelihoods/poisson.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/poisson.py:1)

NLL de conteo de fotones:

`L(x) = mean(|A(x)|^2 - y log(|A(x)|^2))`

Usa `poisson_eps` como piso numerico. Queda fuera del portafolio gaussiano principal y se conserva para bajo conteo o conteo de fotones.
