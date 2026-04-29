# Priors

Los priors actuan en el dominio de la senal compleja, pero casi todos convierten primero `x` a una representacion real intermedia.

Top 4 activo para el agente selector:

- `drunet_legacy`: PnP/denoiser como prior general principal.
- `none`: baseline sin prior.

## Representaciones

Archivo: [utils/prior_repr.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/utils/prior_repr.py:1)

### Dominio `phase`

Si `x` se reorganiza como imagen compleja `X`, entonces:

`rep(X) = angle(X)`

con un canal.

La reconstruccion inversa usa:

`X = exp(i rep)`

### Dominio `cossin`

Se usa:

`rep(X) = [cos(angle(X)), sin(angle(X))]`

con dos canales. La vuelta a complejo normaliza esos dos canales y reconstruye:

`X = rep_1 + i rep_2`

## Prior `none`

Archivo: [blocks/priors/identity.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/priors/identity.py:1)

Es la identidad:

`P(x) = x`

## DRUNet Legacy

Archivo: [blocks/priors/drunet_legacy.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/priors/drunet_legacy.py:1)

Pasos:

1. convierte `x` a `rep`
2. escala cada muestra a rango aproximadamente `[0, 1]`
3. pasa `rep_scaled` por `DRUNet`
4. deshace el escalado
5. vuelve a complejo

Matematicamente se usa un operador aprendido:

`P(x) = Phi^{-1}( D_sigma( S(Phi(x)) ) )`

donde:

- `Phi` es la conversion a `phase` o `cossin`
- `S` es el escalado muestra a muestra
- `D_sigma` es el denoiser DRUNet con nivel `sigma = prior_strength`

## Resumen

- `drunet_legacy`: denoiser aprendido sobre una representacion real.
- `none`: identidad, conservado como baseline sin prior.
