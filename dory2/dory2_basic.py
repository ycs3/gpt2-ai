import json
from tokenizers import Tokenizer
import numpy as np

# Dory2.0 = 52 residual layers, each holding ONE mixer: M = gated delta product, * = attention, - = MLP
#
#   tokens -> embed -> [14 input layers] -> [24 recurrent layers] x 4 loops -> [14 output layers] -> logits
#                                            (same weights every loop)
#
# There is no positional embedding: order comes from the recurrent state and convolution in the M layers.
# A small vector `cond` tells the recurrent and output layers which loop they are in.
# Shapes: T = number of tokens, x is always [T, 3072].

def load_file(path):
    # A safetensors file is: 8-byte header length, JSON header, raw bytes. (safetensors.numpy can't read bfloat16.)
    # memmap leaves the weights on disk until they are used.
    header_len = int(np.fromfile(path, dtype="<u8", count=1)[0])
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    header = json.loads(raw[8:8+header_len].tobytes())
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "BF16", (name, info["dtype"])
        start, end = info["data_offsets"]
        tensors[name] = raw[8+header_len+start:8+header_len+end].view("<u2").reshape(info["shape"])
    return tensors

class State(dict):
    # bfloat16 is the top 16 bits of a float32: shift back up on access.
    # Converting on every access is slowish, but needs ~8 GB of (evictable) memory rather than ~16 GB.
    def __getitem__(self, name):
        return (super().__getitem__(name).astype(np.uint32) << 16).view(np.float32)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))             # = 1 / (1 + exp(-x)), without overflow

def softplus(x):
    return np.logaddexp(0, x)

def silu(x):
    return x * sigmoid(x)

def rms_norm(x, eps):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)

def unit(x):
    return x / np.sqrt(np.sum(x**2, axis=-1, keepdims=True) + 1e-6)

def linear(state, name, x):
    # PyTorch stores linear weights as [out, in], hence the .T (GPT-2's Conv1D is [in, out])
    x = x @ state[name+".weight"].T
    return x + state[name+".bias"] if name+".bias" in state else x

def mlp(state, p, x):
    x = linear(state, p+"up_proj", x)
    x = np.maximum(x, 0)**2                         # squared ReLU
    return linear(state, p+"down_proj", x)

def attention(state, p, x, cfg):
    # Grouped-query attention: 24 query heads share 8 key/value heads (3 each)
    n_head, n_kv, head_sz = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    T = x.shape[0]
    q = linear(state, p+"q_proj", x)                # [T, 24*128]
    k = linear(state, p+"k_proj", x)                # [T, 8*128]
    v = linear(state, p+"v_proj", x)                # [T, 8*128]
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)

    out = []
    for i in range(n_head):
        j = i // (n_head // n_kv)                   # the key/value head that query head i uses
        q_ = q[:,head_sz*i:head_sz*(i+1)]
        k_ = k[:,head_sz*j:head_sz*(j+1)]
        v_ = v[:,head_sz*j:head_sz*(j+1)]
        out.append(softmax(q_ @ k_.T / head_sz**0.5 + mask) @ v_)

    return linear(state, p+"o_proj", np.concatenate(out, axis=1))

def gated_delta_product(state, p, x, cfg):
    # Linear attention as an RNN. Each head's memory S is a [key, value] matrix, an associative array:
    #   read:   S.T @ q          -> the value stored under q
    #   write:  S += beta * outer(k, v - S.T @ k)   -> move what is stored under k towards v (the "delta rule")
    #   forget: S *= decay
    # Every token does: forget once, write m=3 (key, value) pairs in sequence, read once.
    T = x.shape[0]
    m = cfg["linear_num_householder"]                                       # 3 writes per token
    n_v, v_sz = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"] # 96 heads, value size 32
    n_k, k_sz = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]     # 8 key heads, key size 64

    # Project, then mix each channel with its own previous 3 tokens (depthwise causal convolution)
    vkq = np.concatenate([linear(state, p+name, x) for name in ("v_proj", "k_proj", "q_proj")], axis=1)
    kernel = state[p+"conv1d.weight"][:,0,:]                                # [channels, 4], last = current token
    width = kernel.shape[1]
    conv = np.zeros_like(vkq)
    for t in range(T):
        for lag in range(min(width, t+1)):
            conv[t] += kernel[:,width-1-lag] * vkq[t-lag]
    conv = silu(conv)

    v, k, q = np.split(conv, [m*n_v*v_sz, m*n_v*v_sz + m*n_k*k_sz], axis=1)
    v = v.reshape(T, m, n_v, v_sz)
    k = unit(k.reshape(T, m, n_k, k_sz))
    q = unit(q.reshape(T, n_k, k_sz)) / k_sz**0.5

    # Gates, one per head: how much to keep (0..1) and how strongly to write (0..1)
    decay = np.exp(-np.exp(state[p+"A_log"]) * softplus(linear(state, p+"a_proj", x) + state[p+"dt_bias"]))
    beta = sigmoid(linear(state, p+"b_proj", x)).reshape(T, m, n_v)

    out = np.zeros((T, n_v, v_sz), dtype=x.dtype)
    for h in range(n_v):
        g = h // (n_v // n_k)                       # 12 value heads share one key head
        S = np.zeros((k_sz, v_sz), dtype=x.dtype)
        for t in range(T):
            S = S * decay[t,h]
            for i in range(m):
                key = k[t,i,g]
                error = v[t,i,h] - S.T @ key
                S = S + beta[t,i,h] * np.outer(key, error)
            out[t,h] = S.T @ q[t,g]

    # Output gate, then RMSNorm over each group of 12 heads
    out = out.reshape(T, n_v*v_sz) * silu(linear(state, p+"z_proj", x))
    out = rms_norm(out.reshape(T, n_k, -1), cfg["rms_norm_eps"]).reshape(T, n_v*v_sz)
    return linear(state, p+"out_proj", out * state[p+"norm.weight"])

def run_layer(state, layer, x, cond, cfg):
    p = f"model.layers.{layer}."
    x_orig = x
    x = rms_norm(x, cfg["rms_norm_eps"]) * state[p+"norm.weight"]

    if cond is not None:                            # adapt the shared weights to the current loop
        c = p + "loop_conditioning."
        x = x * (1 + linear(state, c+"gamma_head", cond)) + linear(state, c+"beta_head", cond)      # scale, shift
        x = x + linear(state, c+"up_proj", linear(state, c+"adapter_gate", cond) * linear(state, c+"down_proj", x))

    kind = cfg["layer_types"][layer]
    if kind == "linear_attention":
        x = gated_delta_product(state, p+"mixer.", x, cfg)
    elif kind == "full_attention":
        x = attention(state, p+"mixer.", x, cfg)
    elif kind == "mlp":
        x = mlp(state, p+"mixer.", x)

    if cond is not None:
        x = x * (1 + linear(state, c+"gate_head", cond))
    return x_orig + x

def loop_condition(state, progress, budget, cfg):
    # Embed two numbers in (0, 1] like timesteps in a diffusion model: how far along we are, and how many loops we get
    half = cfg["loop_conditioning_hidden_size"] // 2
    freqs = 100 * 100.0 ** (-np.arange(half) / half)
    emb = [f(value * freqs) for value in (progress, budget) for f in (np.cos, np.sin)]
    emb = np.concatenate(emb).astype(np.float32)
    return linear(state, "model.loop_conditioner.mlp.2", silu(linear(state, "model.loop_conditioner.mlp.0", emb)))

def forward(state, tokens, cfg):
    n_in, n_rec, n_loops = cfg["n_input_layers"], cfg["n_recurrent_layers"], cfg["n_recurrent_loops"]
    max_loops, eps = cfg["loop_conditioning_max_loops"], cfg["rms_norm_eps"]
    budget = min(n_loops, max_loops) / max_loops

    x = state["model.embed_tokens.weight"][np.array(tokens)]

    # 1. Input layers
    for layer in range(n_in):
        x = run_layer(state, layer, x, None, cfg)

    # 2. Recurrent layers: refine a latent h, starting from (and always being reminded of) the input layers' output
    x_input = x
    h = x
    s = "model.loop_seam."
    for loop in range(n_loops):
        cond = loop_condition(state, (loop+1) / n_loops, budget, cfg)

        loop_input = h + x_input
        x = loop_input
        if loop > 0:
            x = rms_norm(x, eps) * state[s+"entry_norm.weight"]
            x = x * (1 + linear(state, s+"entry_gamma", cond)) + linear(state, s+"entry_beta", cond)
            x = x + linear(state, s+"input_mix", cond) * x_input

        for layer in range(n_in, n_in+n_rec):
            x = run_layer(state, layer, x, cond, cfg)

        # Move h part of the way towards x, with a learned step size per token and channel
        step = sigmoid(linear(state, "model.state_update.proj", loop_input))
        step = step * softplus(state["model.state_update.base_alpha_raw"])
        exit_gate = linear(state, s+"exit_gate", cond) + (1 if loop == 0 else 0)
        h = h + exit_gate * step * (x - h)

    # 3. Output layers
    x = h
    cond = loop_condition(state, 1.0, budget, cfg)
    for layer in range(n_in+n_rec, cfg["num_hidden_layers"]):
        x = run_layer(state, layer, x, cond, cfg)

    x = rms_norm(x, eps) * state["model.norm_f.weight"]
    return linear(state, "lm_head", x)              # [T, vocab]

def dory2():
    cfg = json.load(open("config.json"))
    encoder = Tokenizer.from_file("tokenizer.json")
    if hasattr(encoder, "compile"):                 # tokenizers >= 1.0
        encoder = encoder.compile()
    index = json.load(open("model.safetensors.index.json"))["weight_map"]
    state = State()
    for shard in sorted(set(index.values())):
        state.update(load_file(shard))
    eos = json.load(open("generation_config.json")).get("eos_token_id", [])
    eos = eos if isinstance(eos, list) else [eos]

    prompt = "The capital of France is"
    # Chat format, with thinking turned off:
    # prompt = "<|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    tokens = encoder.encode(prompt).ids

    for _ in range(20):
        logits = forward(state, tokens, cfg)        # recomputes everything each step: no cache, to stay simple
        next_token = int(np.argmax(logits[-1]))
        if next_token in eos:
            break
        tokens.append(next_token)
        print(encoder.decode(tokens), flush=True)

if __name__ == '__main__':
    dory2()

