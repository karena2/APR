# Solvers

Los solvers actuales del framework estan alineados con familias realmente usadas en phase retrieval y, en particular, en problemas tipo CDP.

## AP

Archivo: [blocks/solvers/ap.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/ap.py:1)

`AP` implementa alternating projections entre:
- el conjunto de consistencia de medicion
- el conjunto de objeto de modulo unidad

En cada iteracion:
1. calcula `u_k = A(x_k)`
2. proyecta al conjunto de amplitud:
   `P_M(u_k) = sqrt(y) * u_k / (|u_k| + eps)`
3. vuelve al dominio objeto:
   `x'_k = A^*(P_M(u_k))`
4. proyecta a modulo unidad:
   `x_{k+1} = x'_k / (|x'_k| + eps)`

## RAAR

Archivo: [blocks/solvers/raar.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/raar.py:1)

`RAAR` ya no colapsa a `AP`. Ahora usa:
- proyeccion de medicion `P_M`
- proyeccion de objeto `P_X`

con `P_X(x) = x / (|x| + eps)`.

El update sigue la forma tipo RAAR:
- `p_k = P_M(x_k)`
- `r_M(x_k) = 2 p_k - x_k`
- `r_X(r_M(x_k)) = 2 P_X(r_M(x_k)) - r_M(x_k)`
- `x_{k+1} = beta * 0.5 * (r_X(r_M(x_k)) + x_k) + (1 - beta) * p_k`

Aqui `beta = raar_beta`.

## Wirtinger Flow

Archivo: [blocks/solvers/wirtinger_flow.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/wirtinger_flow.py:1)

`Wirtinger Flow` hace descenso por gradiente sobre una loss de intensidad.

El codigo usa el residuo:
- `r_I = |A(x)|^2 - y`

y el gradiente se arma con el VJP de intensidad:
- `grad = J_I(x)^T r_I`

Luego actualiza:
- `x_{k+1} = x_k - eta * grad`

con `eta = step_size`.

## TAF

Archivo: [blocks/solvers/taf.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/solvers/taf.py:1)

`TAF` implementa una variante truncada de amplitude flow.

Parte del residuo de amplitud:
- `r_A = |A(x)| - sqrt(y)`

y conserva solo entradas donde la amplitud predicha no es demasiado pequena:
- `|A(x)| >= sqrt(y) / (1 + gamma)`

con `gamma = taf_gamma`.

Sobre ese soporte truncado, el gradiente se calcula como:
- `grad = A^*( mask * r_A * direction )`

y el update es:
- `x_{k+1} = x_k - eta * grad`

con `eta = step_size`.

El solver tambien registra `taf_kept_fraction`, que indica que fraccion de mediciones sobrevivio al truncamiento.

## Nota

`WF` y `TAF` son los solvers mas naturales para tunear con:
- `step_size`
- `max_iters`
- `taf_gamma` en el caso de `TAF`

`RAAR` se tunea con:
- `raar_beta`
- `max_iters`
