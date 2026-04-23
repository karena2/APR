# Inicializaciones

Las inicializaciones construyen una estimacion `x0` a partir de la medicion `y`.

En todos los casos:

- se arranca desde un vector aleatorio complejo normalizado
- se usan `init_power_iters` iteraciones
- al final se estima una norma global con
  `normest = sqrt(mean(y))`
- si `init_project=True`, se proyecta a modulo unidad:
  `x <- x / (|x| + eps)`

Eso ultimo es importante: en este framework la fase pura tiene mucho peso, asi que varias inits terminan sobre la variedad de modulo uno.

## Truncated Spectral

Archivo: [blocks/init/truncated_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/truncated_spectral.py:1)

Ahora `truncated_spectral` implementa la variante truncada que antes vivia en `codex-emma`.

### Mascara truncada

Se construye una mascara binaria con

`M = 1{ y <= alpha * mean(y) }`

donde `alpha = init_truncated_spectral_alpha`.

### Iteracion

1. dado `x_k`, calcula `u_k = A(x_k)`
2. pondera por intensidad truncada:
   `x_{k+1} = A^*((y odot M) odot u_k)`
3. normaliza:
   `x_{k+1} <- x_{k+1} / ||x_{k+1}||`

Al final vuelve a escalar con `sqrt(mean(y))` y opcionalmente proyecta a modulo unidad.

Conceptualmente, esto si es una inicializacion espectral truncada sobre intensidad, no reemplazo de amplitud.

## Robust Spectral

Archivo: [blocks/init/robust_spectral.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/robust_spectral.py:1)

Esta variante selecciona solo mediciones fuertes y luego suaviza espacialmente.

### Soporte truncado

Se define un soporte binario `S` sobre las entradas mas grandes de `y`:

`S_j = 1` si `y_j` esta entre el top `ceil(m / p)`,

donde `m` es el numero total de mediciones y `p = init_robust_truncated_p`.

### Iteracion

Luego itera:

`x_{k+1} = A^*(S odot A(x_k))`

y despues aplica un filtro gaussiano 2D por separado a parte real e imaginaria:

`x_{k+1} <- G_sigma * x_{k+1}`

Finalmente normaliza.

En terminos matematicos, esto aproxima una iteracion de potencia sobre el operador truncado

`A^* diag(S) A`

mas un suavizado espacial extra.

## Null Initialization

Archivo: [blocks/init/null.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/null.py:1)

La idea es explotar el conjunto de mediciones debiles.

### Soporte debil

Se construye un soporte `W` con la fraccion `init_null_frac` de entradas mas pequenas de `y`.

### Objetivo implcito

La implementacion hace descenso proyectado para minimizar la energia del campo sobre ese soporte:

`min_x || W odot A(x) ||^2`

sujeto a una normalizacion iterativa de `x`.

### Iteracion

Si `W` es binario, el gradiente de esa energia es

`grad = A^*(W odot A(x))`

y el codigo actual itera:

`x_{k+1} = Normalize(x_k - eta A^*(W odot A(x_k)))`

con `eta = 1.0`.

## Orthogonality Promoting

Archivo: [blocks/init/orthogonality_promoting.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/init/orthogonality_promoting.py:1)

En este repo comparte la misma mecanica base que `null_init`, pero con:

- soporte debil construido con `init_orthogonal_frac`
- paso mas agresivo `eta = 2.0`

O sea, en la practica implementa otra version de descenso proyectado sobre energia en mediciones debiles:

`x_{k+1} = Normalize(x_k - 2 A^*(W odot A(x_k)))`

La intuicion sigue siendo que una buena senal debe ser casi ortogonal a ciertas mediciones poco informativas.

## Resumen

- `truncated_spectral`: reemplazo de amplitud y retroproyeccion.
- `truncated_spectral`: inicializacion espectral truncada por umbral global sobre intensidad.
- `robust_spectral`: operador truncado sobre mediciones fuertes mas suavizado gaussiano.
- `null_init`: minimizacion de energia en mediciones debiles.
- `orthogonality_promoting`: misma idea que `null_init`, con distinta fraccion y paso.
