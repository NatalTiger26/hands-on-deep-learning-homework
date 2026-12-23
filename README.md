# Hands-on Deep Learning — Homework

Solutions to the five homework notebooks for the **Hands-on Deep Learning** course at Plaksha University. Each notebook has the completed code, the outputs from running it, and written answers to every question.

## Status

| Homework | Topic | Graded parts | Status |
|---|---|---|---|
| [HW1](HW1_ungraded.ipynb) | PyTorch tensors, broadcasting, vectorization | ungraded | ✅ Complete |
| [HW2](HW2.ipynb) | Polynomial regression, random features & double descent, FCN vs. CNN, activations & initialization | Exercises 2 & 3 | ✅ Complete |
| [HW3](HW3.ipynb) | Optimizers & hyperparameter tuning, hand-crafted features (HOG/HSV), rotation augmentation, adversarial examples | Exercises 2 & 4 | ✅ Complete |
| [HW4](HW4.ipynb) | Neural style transfer, variational autoencoder on CelebA | Exercises 1 & 2 | ✅ Complete |
| [HW5](HW5_Diffusion_Models.ipynb) | Diffusion models (DDPM/DDIM), classifier guidance | Exercises 1 & 2 | ✅ Complete |

## Contents

### HW1 — PyTorch basics (ungraded)
Building tensors without loops, broadcasting (Vandermonde and pairwise-distance matrices), indexing, softmax, top-k, and loop-free versions of `eye`, `outer`, `diff` and `scatter_count`. All self-tests pass.

### HW2 — Regression, double descent, FCN vs. CNN
- **Ex. 1:** polynomial regression with autograd gradient descent for degrees 1, 2, 5 and 10 (under- and overfitting).
- **Ex. 2 (graded):** random features model with a frozen first layer and GD with momentum. The averaged test error shows **double descent**: it peaks at 2.58 at the interpolation threshold k = m = 300 and falls to 0.37 at k = 900.
- **Ex. 3 (graded):** MNIST FCN vs. CNN with a shared training module. The CNN gets 98.89% vs. 97.59% for the FCN with 5× fewer parameters. A deeper VGG-style CNN with BatchNorm, dropout and augmentation reaches **89.62% on CIFAR-10** (bonus threshold: 80%).
- **Ex. 4:** ReLU/Sigmoid/Tanh × Xavier/Kaiming/N(0,1) initialization study.

### HW3 — Optimization, features, augmentation, robustness
- **Ex. 1:** SGD vs. Adam vs. AdamW sweep over 10 learning rates for a pretrained VGG11 on CIFAR-10, plus an AdamW learning-rate × weight-decay grid search.
- **Ex. 2 (graded):** linear SVM (multi-class hinge loss) on raw pixels (38.8%) vs. HOG + HSV hue-histogram features (51.2%) vs. both (56.3%), compared with an FCN (53.0%).
- **Ex. 3:** pretrained VGG16 tested on rotated CIFAR-10 images (−150° to 150°). Training with ±15°/±30° rotations raises accuracy at ±30° from about 40% to 74% without hurting accuracy on unrotated images.
- **Ex. 4 (graded):** FGSM attacks on an MNIST CNN. Accuracy drops to 26.7% at ε = 0.2. Adversarial training (random ε, mixed clean + adversarial loss) recovers **89.3% at ε = 0.2** and keeps 98.8% clean accuracy.

### HW4 — Style transfer and VAE
- **Ex. 1 (graded):** Gatys et al. style transfer using SqueezeNet features: content loss, Gram-matrix style loss and total-variation loss. Starting from random noise gives almost the same final image as starting from the content image.
- **Ex. 2 (graded):** convolutional VAE on 64×64 CelebA faces (reparameterization trick, BCE + KL loss), trained for 30 epochs on all 202,599 images (loss 6564.6 → 6304.5 per image). Adding the "smile" attribute vector to a face's latent code makes it smile. CelebA is 58.3% female (65.4% among smiling faces), which explains why the generated faces look mostly female.

### HW5 — Diffusion models
- **Ex. 1 (graded):** closed-form forward noising, ε-prediction training of a small U-Net on 8×8 digits, noise vs. clean-image error as a function of t, and DDPM vs. deterministic DDIM sampling (5/20/50 vs. 200 steps).
- **Ex. 2 (graded):** classifier guidance with a clean-trained vs. noise-trained classifier and guidance strengths w = 0, 1, 4, 8, evaluated by an independent SVM. The noise-aware classifier reaches 0.96 requested-class match at w = 4, vs. 0.56 for the clean classifier.

## Where the notebooks were run

| Notebook | Hardware |
|---|---|
| HW1, HW5 | Laptop CPU. HW5 trains for 1400 instead of 2000 steps on CPU, as the assignment allows; this is noted in the notebook. |
| HW2 | Google Colab GPU |
| HW3 | Ex. 1 sweep on a Colab GPU; Ex. 2 and Ex. 4 on CPU; the Ex. 1 grid search and Ex. 3 on a Kaggle T4 GPU. Because of this, the execution counts are not in top-to-bottom order. |
| HW4 | Kaggle T4 GPU. Kaggle has no Google Drive, so the Drive-mount and CelebA-download cells use Kaggle's copy of CelebA instead; the original Colab code is kept in those cells as comments. |

## Running the notebooks

The notebooks were written for Google Colab, and each one downloads its own data (MNIST, CIFAR-10, CelebA, scikit-learn digits). To run locally:

```bash
pip install torch torchvision matplotlib numpy scikit-learn scikit-image natsort gdown tqdm
jupyter notebook
```

A GPU is strongly recommended for HW3 and HW4. To run HW4 on Colab, uncomment the Google Drive and gdown lines in its data cells. Datasets are not stored in this repository.
