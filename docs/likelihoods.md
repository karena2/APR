# Likelihoods

Los likelihoods definen tres objetos:

- una loss `L(x; y)`
- su gradiente respecto a `x`
- un proximal en el dominio de campo `u = A(x)`

## Amplitude L2

Archivo: [blocks/likelihoods/amplitude_l2.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/amplitude_l2.py:1)

### Loss

La funcion de costo es

`L(x) = 0.5 * mean((|A(x)| - sqrt(y))^2)`

o sea, error cuadratico en amplitud.

### Gradiente

Si `u = A(x)`, `a = |u|` y `d = u / (a + eps)`, entonces

`grad L(x) = A^*((a - sqrt(y)) odot d)`

que es exactamente lo que implementa el codigo.

### Proximal en campo

Para `q = field`, el proximal actua solo sobre la amplitud:

`dir = q / (|q| + eps)`

`amp = (sqrt(y) + rho |q|) / (1 + rho)`

`prox(q) = amp * dir`

## Poisson

Archivo: [blocks/likelihoods/poisson.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/poisson.py:1)

Aqui la variable natural es la intensidad `|A(x)|^2`.

### Loss

La loss implementada es la negativa de log-verosimilitud Poisson promedio:

`L(x) = mean(|A(x)|^2 - y log(|A(x)|^2))`

con truncamiento inferior via `poisson_eps`.

### Gradiente

Si `I(x) = |A(x)|^2`, entonces:

`grad L(x) = 0.5 * J_I(x)^T (1 - y / I(x))`

donde `J_I` es el jacobiano de la intensidad. En el codigo eso se realiza con `intensity_vjp`.

### Proximal en campo

El proximal se resuelve sobre la amplitud `a = |q|` del campo `q`. La solucion cerrada implementada es:

`a^* = [rho a + sqrt((rho a)^2 + 8 (rho + 2) y)] / [2 (rho + 2)]`

y luego:

`prox(q) = a^* * q / (|q| + eps)`

## Huber

Archivo: [blocks/likelihoods/huber.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/likelihoods/huber.py:1)

Esta loss trabaja sobre el residuo de amplitud

`r = |A(x)| - sqrt(y)`

y usa una penalizacion Huber con parametro `delta`.

### Loss

`phi_delta(r) = 0.5 r^2` si `|r| <= delta`

`phi_delta(r) = delta |r| - 0.5 delta^2` si `|r| > delta`

La implementacion escribe esto en forma equivalente como:

`0.5 * quad^2 + delta * lin`

donde `quad = min(|r|, delta)` y `lin = |r| - quad`.

### Gradiente

El gradiente usa el residuo recortado:

`clip(r, -delta, delta)`

y entonces

`grad L(x) = A^*(clip(r, -delta, delta) odot direction)`

### Proximal en campo

El proximal vuelve a actuar sobre amplitud. Con `lambda = 1 / rho` y `s = |q| - sqrt(y)`, se usa:

- region cuadratica:
  `s^* = s / (1 + lambda)` si `|s| <= (1 + lambda) delta`
- region lineal:
  `s^* = s - lambda delta sign(s)` en caso contrario

despues:

`a^* = max(0, sqrt(y) + s^*)`

y

`prox(q) = a^* * q / (|q| + eps)`

## Resumen

- `amplitude_l2`: geometria mas simple en amplitud.
- `poisson`: modelo estadistico sobre intensidad.
- `huber`: robustez a outliers en residuo de amplitud.
