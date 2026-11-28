# Generación de imágenes con GANs (DCGAN) y modelos de difusión (Stable Diffusion)

Actividad **Generación** · Especialización en Inteligencia Artificial · Universidad de Cundinamarca

**Autor:** Juan Camilo Cruz Beltran

## Descripción

Este repositorio contiene la implementación práctica de dos enfoques de generación de imágenes:

1. **DCGAN** (Deep Convolutional Generative Adversarial Network) entrenada en PyTorch para generar rostros sintéticos de 64 × 64 píxeles.
2. **Fine-tuning de Stable Diffusion** con la librería `diffusers`.

Los experimentos se ejecutaron en Google Colab con recursos limitados (GPU gratuita, subconjunto del dataset y pocas épocas), por lo que el objetivo es evidenciar el proceso completo y no obtener resultados perfectos.

## Contenido

| Archivo | Descripción |
|---|---|
| `01_DCGAN_rostros.ipynb` | Implementación, entrenamiento y análisis de una DCGAN con CelebA |

## Notebook 1: DCGAN

- **Framework:** PyTorch
- **Dataset:** CelebA (`nielsr/CelebA-faces`, Hugging Face), subconjunto de 20.000 imágenes
- **Preprocesamiento:** redimensionado y recorte a 64 × 64, normalización a [-1, 1]
- **Arquitectura:**
  - *Generator:* 5 capas `ConvTranspose2d` con BatchNorm y ReLU; salida Tanh. Parte de un vector latente de 100 dimensiones.
  - *Discriminator:* 5 capas `Conv2d` con BatchNorm y LeakyReLU; salida Sigmoid.
- **Entrenamiento:** 15 épocas, lotes de 128, Adam (lr = 0,0002, beta1 = 0,5), pérdida Binary Cross-Entropy.

### Resultados

- La pérdida del Generator tuvo un pico inicial cercano a 29 y luego osciló entre 2 y 10.
- La pérdida del Discriminator se mantuvo estable, mayormente entre 0,3 y 1.
- Las imágenes pasaron de manchas difusas (época 1) a rostros reconocibles pero con distorsiones (época 15).
- No se observó colapso total de modos.

## Requisitos

- Python 3
- PyTorch y torchvision
- `datasets` (Hugging Face)
- matplotlib y numpy

Todo viene preinstalado en Colab, salvo `datasets`, que se instalan desde las primeras celdas de cada notebook.

## Referencias

- Goodfellow, I., et al. (2014). Generative adversarial nets. *Advances in Neural Information Processing Systems, 27*.
- Radford, A., Metz, L., & Chintala, S. (2015). Unsupervised representation learning with deep convolutional generative adversarial networks. *arXiv*. https://arxiv.org/abs/1511.06434
- Rombach, R., et al. (2022). High-resolution image synthesis with latent diffusion models. *CVPR*.
- Liu, Z., et al. (2015). Deep learning face attributes in the wild. *ICCV*.
