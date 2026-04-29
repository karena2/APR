# Priors

Los priors actuan en el dominio de la senal compleja, pero casi todos convierten primero `x` a una representacion real intermedia.

Top 4 activo para el agente selector:

- `drunet_legacy`: PnP/denoiser como prior general principal.
- `tv_legacy`: baseline variacional barato y estable.
- `diffusion`: prior fuerte para casos ambiguos.
- `latent_generator`: prior generativo/latente para dominios controlados.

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

## TV Legacy

Archivo: [blocks/priors/tv_legacy.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/priors/tv_legacy.py:1)

Convierte `x` a la representacion elegida y aplica denoising TV por canal.

La energia implicita es del tipo:

`min_u 0.5 ||u - u0||^2 + lambda TV(u)`

La implementacion usa una variante primal-dual simple por canal con diferencias finitas horizontales y verticales.

Luego reconstruye la senal compleja desde la representacion denoised.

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

## Diffusion Adapter

Archivo: [blocks/priors/diffusion_adapter.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/priors/diffusion_adapter.py:1)

La estructura es muy parecida a `drunet_legacy`, pero el backbone es `ADMUNet`.

En el codigo actual se usa como un operador de restauracion determinista condicionado por una escala `sigma`:

`P(x) = Phi^{-1}( S^{-1}( M_sigma(S(Phi(x))) ) )`

donde `M_sigma` es el modelo diffusion-style usado en modo feed-forward.

No se implementa una cadena de muestreo diffusion completa dentro del prior.

## Latent Generator

Archivo: [blocks/priors/latent_generator_adapter.py](/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear/blocks/priors/latent_generator_adapter.py:1)

Este prior usa un autoencoder.

### Paso 1

Convierte `x` a una representacion real `rep`.

### Paso 2

Codifica:

`z0 = Enc(rep)`

### Paso 3

Optimiza el latente:

`min_z || Dec(z) - rep ||^2`

con Adam durante `latent_steps`.

### Paso 4

Decodifica y mezcla con la representacion original:

`rep_out = (1 - alpha) rep + alpha Dec(z^*)`

donde `alpha = clip(prior_strength, 0, 1)`.

### Paso 5

Reconstruye la senal compleja.

## Resumen

- `drunet_legacy`: denoiser aprendido sobre una representacion real.
- `tv_legacy`: regularizacion variacional clasica.
- `diffusion`: backbone aprendido tipo diffusion, usado como adaptador determinista.
- `latent_generator`: proyeccion aproximada a una variedad generativa via autoencoder.
- `none`: identidad, conservado como baseline sin prior.
