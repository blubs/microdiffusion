# microdiffusion

A complete Denoising Diffusion model in pure, dependency-free Python. The entire algorithm — autograd, training, and sampling — in a single readable file. No PyTorch, no NumPy, no nothing.

Inspired by Karpathy's [micrograd](https://github.com/karpathy/micrograd) and [makemore](https://github.com/karpathy/makemore).

## What's in here

| File | Lines | What it does |
|---|---|---|
| `microdiffusion.py` | ~200 | Unconditional DDPM on MNIST 8x8. The whole algorithm. |
| `microdiffusion_cfg.py` | ~230 | + class conditioning + classifier-free guidance. "Give me a 7." |
| `generate.py` | — | Runs `microdiffusion` with training evolution snapshots → MP4 |
| `generate_cfg.py` | — | Runs `microdiffusion_cfg` with training evolution snapshots → MP4 |

## How it works

A diffusion model learns to reverse a noising process:

1. **Forward**: gradually add Gaussian noise to an image over T steps until it's pure static
2. **Reverse**: train a neural network to predict the clean image from the noisy one
3. **Sample**: start from pure noise, repeatedly denoise → an image appears

The neural net is a tiny MLP (~4,500 params) with sinusoidal time embedding. Training uses x0-prediction (predict the clean image, not the noise) with Adam and cosine LR decay. Sampling uses DDIM (deterministic).

The CFG version adds a one-hot class label to the input and drops it 10% of the time during training. At inference, it blends conditional and unconditional predictions to steer generation toward a specific digit class.

## Training evolution

The model learning to generate digits over 5,000 training steps:

https://github.com/user-attachments/assets/training_evolution.mp4

## Denoising process

A trained model turning pure noise into digits in 20 DDIM steps:

https://github.com/user-attachments/assets/denoising_process.mp4

## Generated samples

Unconditional:

![Generated samples](samples/generated_samples.png)

Class-conditional (rows = digits 0-9):

![Generated samples CFG](samples/generated_samples_cfg.png)

## Run it yourself

```bash
python microdiffusion.py      # unconditional (~5 min)
python microdiffusion_cfg.py  # class-conditional (~6 min)
```

Downloads MNIST automatically on first run. Outputs `generated_samples.png`.

To generate the training evolution videos:

```bash
python generate.py        # → runs/<timestamp>/training_evolution.mp4
python generate_cfg.py    # → runs/<timestamp>/training_evolution.mp4
```

Requires `ffmpeg` for MP4 encoding.

## Architecture

```
Input: [noisy_image (64) | time_embedding (8) | class_onehot (10)] = 82 dims
  → Linear 82 → 32, ReLU
  → Linear 32 → 64
Output: predicted clean image (64 pixels = 8x8)
```

- **Noise schedule**: cosine, T=20 steps
- **Optimizer**: Adam (lr=0.01, cosine decay)
- **Training**: 5,000 steps, batch size 1, x0-prediction
- **Sampling**: DDIM (deterministic)
- **CFG guidance scale**: 3.0
