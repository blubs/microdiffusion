"""
Class-conditional diffusion training with visualization output.
Saves training evolution + denoising process, produces MP4 videos.
Run this to generate the CFG sample videos for the README.
"""

import os
import math
import random
import struct
import zlib
import subprocess
from datetime import datetime

random.seed(42)

run_dir = f'runs/{datetime.now().strftime("%Y%m%d_%H%M%S")}_cfg'
train_dir = f'{run_dir}/train'
denoise_dir = f'{run_dir}/test_denoise'
for d in [run_dir, train_dir, denoise_dir]:
    os.makedirs(d, exist_ok=True)
print(f"run dir: {run_dir}")

# --- PNG I/O ---

def write_png(filename, pixels, w, h):
    def chunk(ty, d):
        c = ty + d
        return struct.pack('>I', len(d)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    raw = b''.join(b'\x00' + bytes(pixels[y*w:(y+1)*w]) for y in range(h))
    with open(filename, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n')
        f.write(chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0)))
        f.write(chunk(b'IDAT', zlib.compress(raw)))
        f.write(chunk(b'IEND', b''))

# --- Dataset ---

for fname, url_suffix in [('mnist_train.gz', 'train-images-idx3-ubyte.gz'),
                           ('mnist_labels.gz', 'train-labels-idx1-ubyte.gz')]:
    if not os.path.exists(fname):
        import urllib.request
        urllib.request.urlretrieve(f'https://storage.googleapis.com/cvdf-datasets/mnist/{url_suffix}', fname)
        print(f"downloaded {fname}")

import gzip
with gzip.open('mnist_train.gz', 'rb') as f:
    _, n_total, _, _ = struct.unpack('>IIII', f.read(16))
    mnist_imgs = f.read()
with gzip.open('mnist_labels.gz', 'rb') as f:
    _, _ = struct.unpack('>II', f.read(8))
    mnist_labels = f.read()

img_size = 8
n_pixels = img_size * img_size
n_classes = 10
n_train = 2000
images, labels = [], []
for idx in range(n_train):
    base = idx * 784
    img = []
    for by in range(8):
        for bx in range(8):
            s = sum(mnist_imgs[base + (2 + by*3 + dy) * 28 + 2 + bx*3 + dx] for dy in range(3) for dx in range(3))
            img.append(s / (9 * 255) * 2 - 1)
    images.append(img)
    labels.append(mnist_labels[idx])
combined = list(zip(images, labels))
random.shuffle(combined)
images, labels = zip(*combined)
images, labels = list(images), list(labels)
print(f"num images: {len(images)}, resolution: {img_size}x{img_size}, classes: 0-9")

def to_u8(v): return max(0, min(255, int((v + 1) / 2 * 255)))

def save_grid(filename, imgs, ncol=5, scale=8):
    nrow = (len(imgs) + ncol - 1) // ncol
    s = img_size * scale
    gw, gh = ncol * s, nrow * s
    grid = [0] * (gw * gh)
    for idx, img in enumerate(imgs):
        r, c = idx // ncol, idx % ncol
        for y in range(s):
            for x in range(s):
                grid[(r*s + y) * gw + c*s + x] = to_u8(img[(y // scale) * img_size + x // scale])
    write_png(filename, grid, gw, gh)

save_grid(f'{run_dir}/training_samples.png', images[:80], ncol=10)

# --- Autograd ---

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data**other, (self,), f'**{other}')
        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    def __repr__(self): return f"Value(data={self.data:.4f})"

# --- Model ---

n_time = 8
n_hidden = 32
matrix = lambda nout, nin, std=0.02: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
state_dict = {
    'fc1': matrix(n_hidden, n_pixels + n_time + n_classes),
    'fc2': matrix(n_pixels, n_hidden),
}
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")

def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def time_emb(t, dim):
    emb = []
    for i in range(dim // 2):
        freq = math.exp(-math.log(1000) * i / (dim // 2))
        emb.extend([math.sin(t * freq), math.cos(t * freq)])
    return emb

def onehot(label):
    v = [0.0] * n_classes
    if label is not None:
        v[label] = 1.0
    return v

def denoise(x_noisy, t, label):
    x = [Value(v) for v in x_noisy] + [Value(v) for v in time_emb(t, n_time)] + [Value(v) for v in onehot(label)]
    x = [xi.relu() for xi in linear(x, state_dict['fc1'])]
    return linear(x, state_dict['fc2'])

def predict(x_noisy, t, label):
    x = list(x_noisy) + time_emb(t, n_time) + onehot(label)
    for name in ['fc1', 'fc2']:
        w = state_dict[name]
        x = [sum(w[r][c].data * x[c] for c in range(len(x))) for r in range(len(w))]
        if name != 'fc2':
            x = [max(0.0, xi) for xi in x]
    return x

def predict_cfg(x_noisy, t, label, guidance=3.0):
    x0_cond = predict(x_noisy, t, label)
    x0_uncond = predict(x_noisy, t, None)
    return [x0_uncond[i] + guidance * (x0_cond[i] - x0_uncond[i]) for i in range(n_pixels)]

# --- Noise schedule ---

T = 20
alpha_bar = [max(math.cos((t + 1) / T * math.pi / 2) ** 2, 1e-5) for t in range(T)]
beta = [min(1 - alpha_bar[0], 0.999)] + [min(1 - alpha_bar[t] / alpha_bar[t-1], 0.999) for t in range(1, T)]
alpha = [1 - b for b in beta]
alpha_bar_prev = [1.0] + alpha_bar[:-1]

def ddim_step(x, t, x0_pred):
    x0_pred = [max(-1.0, min(1.0, v)) for v in x0_pred]
    sab = math.sqrt(alpha_bar[t])
    s1ab = max(math.sqrt(1 - alpha_bar[t]), 1e-5)
    eps = [(x[i] - sab * x0_pred[i]) / s1ab for i in range(n_pixels)]
    sab_p = math.sqrt(alpha_bar_prev[t])
    s1ab_p = math.sqrt(1 - alpha_bar_prev[t])
    return [sab_p * x0_pred[i] + s1ab_p * eps[i] for i in range(n_pixels)]

# Fixed eval: one of each digit (0-9)
eval_rng = random.Random(123)
eval_noise = [[eval_rng.gauss(0, 1) for _ in range(n_pixels)] for _ in range(n_classes)]

def sample_eval(guidance=3.0):
    imgs = []
    for digit in range(n_classes):
        x = list(eval_noise[digit])
        for t in reversed(range(T)):
            x = ddim_step(x, t, predict_cfg(x, t, digit, guidance))
        imgs.append(x)
    return imgs

# --- Training ---

p_uncond = 0.1
learning_rate, beta1, beta2, eps_adam = 1e-2, 0.9, 0.95, 1e-8
m_buf = [0.0] * len(params)
v_buf = [0.0] * len(params)
num_steps = 5000
snapshot_every = 10

save_grid(f'{train_dir}/{0:05d}.png', sample_eval())

for step in range(num_steps):
    x0 = images[step % len(images)]
    label = labels[step % len(images)]
    t = random.randint(0, T - 1)
    noise = [random.gauss(0, 1) for _ in range(n_pixels)]

    sab = math.sqrt(alpha_bar[t])
    s1ab = math.sqrt(1 - alpha_bar[t])
    x_noisy = [sab * x0[i] + s1ab * noise[i] for i in range(n_pixels)]

    train_label = None if random.random() < p_uncond else label

    x0_pred = denoise(x_noisy, t, train_label)
    loss = sum((x0_pred[i] - x0[i]) ** 2 for i in range(n_pixels)) * (1 / n_pixels)
    loss.backward()

    lr_t = learning_rate * 0.5 * (1 + math.cos(math.pi * step / num_steps))
    for i, p in enumerate(params):
        m_buf[i] = beta1 * m_buf[i] + (1 - beta1) * p.grad
        v_buf[i] = beta2 * v_buf[i] + (1 - beta2) * p.grad ** 2
        m_hat = m_buf[i] / (1 - beta1 ** (step + 1))
        v_hat = v_buf[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

    if step == 0: avg_loss = loss.data
    avg_loss = 0.99 * avg_loss + 0.01 * loss.data
    if (step + 1) % 100 == 0:
        print(f"step {step+1:5d} / {num_steps:5d} | loss {loss.data:.4f} | avg {avg_loss:.4f}")

    if (step + 1) % snapshot_every == 0:
        save_grid(f'{train_dir}/{step+1:05d}.png', sample_eval())

# --- Final sampling ---
print("\n--- sampling ---")

all_samples = []
for digit in range(n_classes):
    for _ in range(8):
        x = [random.gauss(0, 1) for _ in range(n_pixels)]
        for t in reversed(range(T)):
            x = ddim_step(x, t, predict_cfg(x, t, digit))
        all_samples.append(x)
save_grid(f'{run_dir}/generated_samples.png', all_samples, ncol=8)
print("saved generated_samples.png (rows = digits 0-9)")

# Denoising evolution: one of each digit
print("saving denoising evolution...")
denoise_noise = [[eval_rng.gauss(0, 1) for _ in range(n_pixels)] for _ in range(n_classes)]
xs = [list(n) for n in denoise_noise]
save_grid(f'{denoise_dir}/{0:03d}.png', xs)
for t in reversed(range(T)):
    for digit in range(n_classes):
        xs[digit] = ddim_step(xs[digit], t, predict_cfg(xs[digit], t, digit))
    save_grid(f'{denoise_dir}/{T - t:03d}.png', xs)
print(f"saved {T+1} denoising frames")

# --- Videos (h264 + yuv420p) ---

def make_video(input_dir, pattern, output, fps=24):
    try:
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(fps),
            '-pattern_type', 'glob', '-i', f'{input_dir}/{pattern}',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-crf', '18', '-preset', 'fast',
            f'{run_dir}/{output}'
        ], capture_output=True, check=True)
        print(f"saved {output}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"ffmpeg not available or failed for {output}, skipping video")

make_video(train_dir, '*.png', 'training_evolution.mp4', fps=24)
make_video(denoise_dir, '*.png', 'denoising_process.mp4', fps=6)

print(f"\ndone! all outputs in {run_dir}/")
