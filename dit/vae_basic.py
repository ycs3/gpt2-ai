import json
import struct
import numpy as np

def load_safetensors(path):
    # 8 bytes: header length, then a json header describing each tensor, then all the raw bytes
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = f.read()
    state = {}
    for name, info in header.items():
        if name.startswith(("decoder.", "post_quant_conv.")):  # the encoder half is not needed
            start, end = info["data_offsets"]
            state[name] = np.frombuffer(data[start:end], dtype=np.float32).reshape(info["shape"])
    return state

def softmax(x):
    max_x = np.max(x, axis=1, keepdims=True)
    e_x = np.exp(x - max_x)
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def silu(x):
    return x / (1 + np.exp(-x))

# From here on, x is an image-like array [channels, height, width]

def group_norm(x, scale, shift):
    # like layer norm, but over groups of channels and all their pixels: 32 groups, each with its own mean/var
    out = np.zeros_like(x)
    group_sz = x.shape[0] // 32
    for i in range(32):
        group = x[group_sz*i:group_sz*(i+1)]
        out[group_sz*i:group_sz*(i+1)] = (group - np.mean(group)) / np.sqrt(np.var(group) + 1e-6)
    return out * scale[:, None, None] + shift[:, None, None]

def conv(x, weight, bias):
    # weight: [channels out, channels in, k, k]. Each output pixel is a weighted sum of the k*k input
    # pixels around it. Instead of looping over pixels, loop over the k*k neighbor positions: for each
    # one, shift the whole image and mix its channels with a matmul.
    c_out, c_in, k, _ = weight.shape
    _, h, w = x.shape
    pad = k // 2  # surround with zeros so the output keeps the same size
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((c_out, h * w), dtype=np.float32)
    for row in range(k):
        for col in range(k):
            shifted = padded[:, row:row+h, col:col+w]
            w_ = np.ascontiguousarray(weight[:, :, row, col])  # copy: older numpy is very slow without it
            out += w_ @ shifted.reshape(c_in, h * w)
    return out.reshape(c_out, h, w) + bias[:, None, None]

def upsample(x):
    # double the height and width by repeating every pixel in a 2x2 block
    c, h, w = x.shape
    out = np.zeros((c, 2*h, 2*w), dtype=np.float32)
    for row in range(2):
        for col in range(2):
            out[:, row::2, col::2] = x
    return out

def resnet(state, p, x):
    # (norm, silu, conv) twice, plus a skip connection
    x_orig = x
    x = silu(group_norm(x, state[p+"norm1.weight"], state[p+"norm1.bias"]))
    x = conv(x, state[p+"conv1.weight"], state[p+"conv1.bias"])
    x = silu(group_norm(x, state[p+"norm2.weight"], state[p+"norm2.bias"]))
    x = conv(x, state[p+"conv2.weight"], state[p+"conv2.bias"])
    if p+"conv_shortcut.weight" in state:  # when the channel count changes, a 1x1 conv resizes the skip
        x_orig = conv(x_orig, state[p+"conv_shortcut.weight"], state[p+"conv_shortcut.bias"])
    return x_orig + x

def attention(state, p, x):
    # single-head self-attention where every pixel is a token
    x_orig = x
    c, h, w = x.shape
    x = group_norm(x, state[p+"group_norm.weight"], state[p+"group_norm.bias"])
    x = x.reshape(c, h * w).T  # [pixels, channels]

    q = x @ state[p+"query.weight"].T + state[p+"query.bias"]
    k = x @ state[p+"key.weight"].T + state[p+"key.bias"]
    v = x @ state[p+"value.weight"].T + state[p+"value.bias"]
    x = softmax(q @ k.T / c**0.5) @ v

    x = x @ state[p+"proj_attn.weight"].T + state[p+"proj_attn.bias"]
    return x_orig + x.T.reshape(c, h, w)

def decode(state, z):
    # z: latent [4, 32, 32] -> image [3, 256, 256], values about -1..1
    x = (z / 0.18215).astype(np.float32)  # undo the scaling that gave the latents unit variance for DiT

    x = conv(x, state["post_quant_conv.weight"], state["post_quant_conv.bias"])
    x = conv(x, state["decoder.conv_in.weight"], state["decoder.conv_in.bias"])      # [512, 32, 32]

    # middle: the only place where far-apart pixels can look at each other directly
    x = resnet(state, "decoder.mid_block.resnets.0.", x)
    x = attention(state, "decoder.mid_block.attentions.0.", x)
    x = resnet(state, "decoder.mid_block.resnets.1.", x)

    # up: [512, 32, 32] -> [512, 64, 64] -> [512, 128, 128] -> [256, 256, 256] -> [128, 256, 256]
    for block in range(4):
        p = f"decoder.up_blocks.{block}."
        for i in range(3):
            x = resnet(state, p+f"resnets.{i}.", x)
        if block < 3:
            x = upsample(x)
            x = conv(x, state[p+"upsamplers.0.conv.weight"], state[p+"upsamplers.0.conv.bias"])
        print(f"up block {block+1}/4: {x.shape}")

    x = silu(group_norm(x, state["decoder.conv_norm_out.weight"], state["decoder.conv_norm_out.bias"]))
    return conv(x, state["decoder.conv_out.weight"], state["decoder.conv_out.bias"])  # [3, 256, 256]

def save_bmp(x, path):
    img = np.clip((x + 1) * 127.5, 0, 255).astype(np.uint8)
    img = img.transpose(1, 2, 0)  # [height, width, rgb]
    h, w, _ = img.shape
    # .bmp = 54 byte header + raw pixels in blue, green, red order
    header = b"BM" + struct.pack("<IIIIiiHHIIIIII", 54 + img.size, 0, 54, 40, w, -h, 1, 24, 0, img.size, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(header + img[:, :, ::-1].tobytes())

if __name__ == '__main__':
    state = load_safetensors("diffusion_pytorch_model.safetensors")
    z = np.load("latent.npy")  # written by dit_basic.py
    save_bmp(decode(state, z), "image.bmp")

