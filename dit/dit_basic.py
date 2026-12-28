import os
import pickle
import struct
import zipfile
import numpy as np

def load_pt(path):
    # A .pt file is a zip: data.pkl describes the tensors, data/0, data/1, ... hold their raw bytes
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]

    def rebuild_tensor(storage, offset, shape, stride, *_):
        return np.lib.stride_tricks.as_strided(storage[offset:], shape, [4*s for s in stride])

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):  # stand-ins for the only 3 names the file refers to
            return {"OrderedDict": dict, "FloatStorage": np.float32, "_rebuild_tensor_v2": rebuild_tensor}[name]
        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            return np.frombuffer(zf.read(pkl.replace("data.pkl", f"data/{key}")), dtype=dtype)

    return Unpickler(zf.open(pkl)).load()

def softmax(x):
    max_x = np.max(x, axis=1, keepdims=True)
    e_x = np.exp(x - max_x)
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def layer_norm(x):
    # no learned scale/shift here: in DiT those come from the conditioning vector (adaLN)
    return (x - np.mean(x, axis=1, keepdims=True)) / np.sqrt(np.var(x, axis=1, keepdims=True) + 1e-6)

def gelu(x):
    return 0.5 * x * (1 + np.tanh((2 / np.pi)**0.5 * (x + 0.044715 * x**3)))

def silu(x):
    return x / (1 + np.exp(-x))

def dit(state, z, t, label):
    # z: noisy latent [4, 32, 32], t: timestep 0..999, label: class 0..999 (1000 = "no class")
    # returns the predicted noise [4, 32, 32] and the predicted variance [4, 32, 32]

    # 1. patchify: each 2x2 patch (4 channels * 2 * 2 = 16 numbers) becomes one token
    #    (stored as a conv, but with kernel = stride = 2 it is just a matmul per patch)
    w = state["x_embedder.proj.weight"].reshape(1152, 16)
    x = np.zeros((256, 1152), dtype=np.float32)
    for i in range(16):
        for j in range(16):
            patch = z[:, 2*i:2*i+2, 2*j:2*j+2]
            x[16*i+j] = w @ patch.reshape(16) + state["x_embedder.proj.bias"]
    x = x + state["pos_embed"][0]

    # 2. conditioning vector c = timestep embedding + class embedding
    t_emb = np.zeros(256, dtype=np.float32)
    for i in range(128):
        freq = 10000 ** (-i / 128)
        t_emb[i] = np.cos(t * freq)
        t_emb[128+i] = np.sin(t * freq)
    t_emb = state["t_embedder.mlp.0.weight"] @ t_emb + state["t_embedder.mlp.0.bias"]
    t_emb = silu(t_emb)
    t_emb = state["t_embedder.mlp.2.weight"] @ t_emb + state["t_embedder.mlp.2.bias"]
    c = silu(t_emb + state["y_embedder.embedding_table.weight"][label])

    # 3. transformer
    for layer in range(28):
        p = f"blocks.{layer}."

        # adaLN-Zero: c decides how to shift, scale and gate this layer
        ada = state[p+"adaLN_modulation.1.weight"] @ c + state[p+"adaLN_modulation.1.bias"]
        shift1, scale1, gate1, shift2, scale2, gate2 = ada.reshape(6, 1152)

        x_orig = x
        x = layer_norm(x) * (1 + scale1) + shift1

        x = x @ state[p+"attn.qkv.weight"].T + state[p+"attn.qkv.bias"]
        q, k, v = x[:,:1152], x[:,1152:1152*2], x[:,1152*2:]

        n_head = 16
        head_sz = 1152 // n_head
        x = []
        for i in range(n_head):
            q_ = q[:,head_sz*i:head_sz*(i+1)]
            k_ = k[:,head_sz*i:head_sz*(i+1)]
            v_ = v[:,head_sz*i:head_sz*(i+1)]

            x_ = q_ @ k_.T / head_sz**0.5  # no causal mask: every patch sees every patch
            x_ = softmax(x_)
            x_ = x_ @ v_
            x.append(x_)
        x = np.concatenate(x, axis=1)

        x = x @ state[p+"attn.proj.weight"].T + state[p+"attn.proj.bias"]
        x = x_orig + gate1 * x

        x_orig = x
        x = layer_norm(x) * (1 + scale2) + shift2

        x = x @ state[p+"mlp.fc1.weight"].T + state[p+"mlp.fc1.bias"]
        x = gelu(x)
        x = x @ state[p+"mlp.fc2.weight"].T + state[p+"mlp.fc2.bias"]
        x = x_orig + gate2 * x

    # 4. final layer: each token becomes 2*2*8 numbers
    ada = state["final_layer.adaLN_modulation.1.weight"] @ c + state["final_layer.adaLN_modulation.1.bias"]
    shift, scale = ada.reshape(2, 1152)
    x = layer_norm(x) * (1 + scale) + shift
    x = x @ state["final_layer.linear.weight"].T + state["final_layer.linear.bias"]

    # 5. unpatchify: put each token's 2x2 patch back where it came from
    out = np.zeros((8, 32, 32), dtype=np.float32)
    for i in range(16):
        for j in range(16):
            patch = x[16*i+j].reshape(2, 2, 8)  # row, column, channel
            for row in range(2):
                for col in range(2):
                    out[:, 2*i+row, 2*j+col] = patch[row, col]
    return out[:4], out[4:]

def sample(state, label, steps, cfg_scale, seed):
    rng = np.random.default_rng(seed)

    # The model was trained with 1000 noise levels; alpha_bar[t] = how much image is left at level t.
    # We only visit `steps` of them, evenly spaced.
    alpha_bar = np.cumprod(1 - np.linspace(0.0001, 0.02, 1000))
    timesteps = np.round(np.linspace(0, 999, steps)).astype(int)

    z = rng.standard_normal((4, 32, 32))  # start from pure noise
    os.makedirs("steps", exist_ok=True)
    save_preview(z, "steps/step_000.bmp")

    for i in reversed(range(steps)):
        t = timesteps[i]
        print(f"step {steps-i}/{steps} (t={t})")

        # classifier-free guidance: run with and without the class, then exaggerate the difference
        # (the released DiT code only does this for the first 3 of the 4 channels)
        eps, var = dit(state, z.astype(np.float32), t, label)
        eps_uncond, _ = dit(state, z.astype(np.float32), t, 1000)
        eps[:3] = eps_uncond[:3] + cfg_scale * (eps[:3] - eps_uncond[:3])

        # DDPM step: guess the clean latent z0, then move z part of the way towards it
        ab = alpha_bar[t]
        ab_prev = alpha_bar[timesteps[i-1]] if i > 0 else 1.0
        beta = 1 - ab / ab_prev
        z0 = (z - np.sqrt(1 - ab) * eps) / np.sqrt(ab)
        z = (np.sqrt(ab_prev) * beta * z0 + np.sqrt(1 - beta) * (1 - ab_prev) * z) / (1 - ab)

        # add back a little noise (except at the end); the model picks the variance between two bounds
        if i > 0:
            log_max = np.log(beta)
            log_min = np.log(beta * (1 - ab_prev) / (1 - ab))
            frac = (var + 1) / 2
            log_var = frac * log_max + (1 - frac) * log_min
            z = z + np.exp(0.5 * log_var) * rng.standard_normal(z.shape)

        save_preview(z, f"steps/step_{steps-i:03d}.bmp")  # watch the image appear out of the noise

    return z

def save_preview(z, path):
    # Turning the latent into a real 256x256 image needs the Stable Diffusion VAE decoder, a separate model
    # (see vae_basic.py). This is a rough stand-in: a fixed linear map from the 4 latent channels to RGB.
    to_rgb = np.array([[ 0.298,  0.207,  0.208],
                       [ 0.187,  0.286,  0.173],
                       [-0.158,  0.189,  0.264],
                       [-0.184, -0.271, -0.473]])
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(32):
        for j in range(32):
            rgb = z[:, i, j] @ to_rgb                                      # about -1..1
            img[8*i:8*i+8, 8*j:8*j+8] = np.clip((rgb + 1) * 127.5, 0, 255)  # 8x8 block of one color
    # .bmp = 54 byte header + raw pixels in blue, green, red order
    header = b"BM" + struct.pack("<IIIIiiHHIIIIII", 54 + img.size, 0, 54, 40, 256, -256, 1, 24, 0, img.size, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(header + img[:, :, ::-1].tobytes())

if __name__ == '__main__':
    state = load_pt("DiT-XL-2-256x256.pt")
    z = sample(state, label=207, steps=50, cfg_scale=4.0, seed=0)  # ImageNet class 207 = golden retriever
    np.save("latent.npy", z)  # vae_basic.py turns this into the real image
    save_preview(z, "preview.bmp")

