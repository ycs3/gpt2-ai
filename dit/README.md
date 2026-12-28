# DiT in plain numpy

Generate a 256×256 image with a Diffusion Transformer, using only numpy and the Python standard library.

The code is written to be read: it is short, mostly flat, and spells out the interesting transformations as
loops instead of hiding them in a framework. It is inference only, runs on the CPU, and makes one image at a time.

| File | What it does |
|---|---|
| `dit_basic.py` | Runs DiT-XL/2: turns random noise into a small "latent" image, guided by a class label |
| `vae_basic.py` | Runs the Stable Diffusion VAE decoder: turns the latent into the final image |

```
random noise ──► dit_basic.py ──► latent.npy ──► vae_basic.py ──► image.bmp
  4×32×32          50 steps         4×32×32         1 pass         256×256 RGB
```

## Prerequisites

- Python 3 and numpy (tested with Python 3.13 and numpy 2.5.3)
- About 3 GB of free memory and 3.1 GB of disk space
- Two weight files, placed in the same folder as the scripts, with their names unchanged:

| File | Size | Source |
|---|---|---|
| `DiT-XL-2-256x256.pt` | 2.7 GB | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) |
| `diffusion_pytorch_model.safetensors` | 335 MB | [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema) |

```bash
pip install numpy
curl -L -O https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt
curl -L -O https://huggingface.co/stabilityai/sd-vae-ft-ema/resolve/main/diffusion_pytorch_model.safetensors
```

PyTorch is not needed: both weight formats are read directly.

## Usage

Run both scripts from the folder that holds the weights:

```bash
python dit_basic.py
python vae_basic.py
```

On a 4-core CPU the first takes about 2 minutes and the second about 6 seconds.

| Output | Written by | Contents |
|---|---|---|
| `steps/step_000.bmp` ... `step_050.bmp` | `dit_basic.py` | Rough preview after each step; 000 is pure noise |
| `preview.bmp` | `dit_basic.py` | Rough preview of the finished latent |
| `latent.npy` | `dit_basic.py` | The finished latent, input for `vae_basic.py` |
| `image.bmp` | `vae_basic.py` | The final image |

The previews are blocky because they map each latent pixel straight to a color, without the VAE.
Each run overwrites the previous outputs.

### Settings

Edit the `sample(...)` call at the bottom of `dit_basic.py`:

| Setting | Default | Meaning |
|---|---|---|
| `label` | 207 | ImageNet class, 0 to 999 |
| `steps` | 50 | Denoising steps. More is slower; the official script uses 250 |
| `cfg_scale` | 4.0 | How strongly to push towards the class. 1.0 = no extra push |
| `seed` | 0 | Starting noise. Change it to get a different image |

Some classes to try: 88 macaw, 207 golden retriever, 279 arctic fox, 360 otter, 387 red panda, 417 balloon,
974 geyser, 980 volcano.

## How it works

**DiT** is trained to look at a noisy latent and predict the noise in it. Starting from pure noise, `sample`
removes a little of the predicted noise at each step until a clean latent is left. The network (`dit`) is a
transformer much like GPT-2, with these differences:

- Tokens are 2×2 patches of the latent (256 of them) instead of pieces of words.
- Attention has no causal mask: every patch sees every other patch.
- The timestep and class decide how each layer shifts, scales and gates its values (adaLN-Zero).
- It runs twice per step, with and without the class, and exaggerates the difference (classifier-free guidance).

**The VAE decoder** is a convolutional network that grows the latent from 32×32 to 256×256. It is a stack of
residual blocks (group norm, SiLU, convolution) with upsampling in between, and one attention layer near the start.
The VAE's encoder is only needed to compress real images, so it is left out.

## Accuracy

Compared with the PyTorch originals, given the same inputs:

| Check | Largest difference |
|---|---|
| DiT, one forward pass | 2e-5 |
| DiT, 6-step sampling run | 5e-5 |
| VAE decoder | 3e-6 |

The same seed does not give the same image as the official script, because numpy and PyTorch generate different
random numbers.

## Troubleshooting

- **`FileNotFoundError`**: run the scripts from the folder that holds the weights, and run `dit_basic.py` first.
- **`KeyError` in `vae_basic.py`**: the VAE file came from another repo that names its tensors differently.
  Use the one linked above.
- **Very slow**: numpy may be missing a fast matmul library (BLAS). Check with
  `python -c "import numpy; numpy.show_config()"`, and reinstall with `pip install numpy` if none is listed.

## Credits and licenses

- DiT: [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748), Peebles & Xie.
  Its code and weights are licensed CC-BY-NC 4.0 (**non-commercial use only**).
- VAE: `sd-vae-ft-ema` by Stability AI, MIT license.

