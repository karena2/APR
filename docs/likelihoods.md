# Likelihoods

Los likelihoods activos siguen el top 4 recomendado para el regimen gaussiano del proyecto:

- `amplitude`
- `robust`
- `gaussian`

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
