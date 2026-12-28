# Qwen3-TTS 0.6B (CustomVoice), text to speech in numpy. Three networks run one after the other:
#
#   text -> [talker, 28 layers] -> code 0 of each audio frame   (one frame = 80 ms of sound)
#              ^        |
#              |        v
#              +- [code predictor, 5 layers] -> codes 1..15 of the same frame
#
#   all frames x 16 codes -> [speech decoder, 8 layers + convolutions] -> 24 kHz waveform
#
# Arrays are always (time, channels). Weights are stored as (out, in), hence "x @ weight.T".
import json
import wave
from math import erf
import numpy as np
import tiktoken

# special ids in the text vocabulary
IM_START, ASSISTANT, NEWLINE = 151644, 77091, 198
TEXT_PAD, TEXT_BOS, TEXT_EOS = 151671, 151672, 151673
# special ids in the audio code vocabulary (0..2047 are real sounds)
CODE_PAD, CODE_BOS, CODE_EOS, THINK, THINK_BOS, THINK_EOS = 2148, 2149, 2150, 2154, 2156, 2157
LANGUAGE = {"english": 2050, "german": 2053, "spanish": 2054, "chinese": 2055, "japanese": 2058,
            "french": 2061, "korean": 2064, "russian": 2069, "italian": 2070, "portuguese": 2071}
SPEAKER = {"aiden": 2861, "sohee": 2864, "ono_anna": 2873, "eric": 2875, "dylan": 2878,
           "uncle_fu": 3010, "ryan": 3061, "vivian": 3065, "serena": 3066}

# ---------------------------------------------------------------- files

def load_safetensors(path):
    # file layout: 8 bytes header length | json header | raw tensor bytes
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    start = 8 + int(raw[:8].view(np.uint64)[0])
    header = json.loads(raw[8:start].tobytes())
    header.pop("__metadata__", None)

    state = {}
    for name, info in header.items():
        a, b = info["data_offsets"]
        x = np.asarray(raw[start+a:start+b])
        if info["dtype"] == "BF16":  # numpy has no bfloat16, but it is just the top half of a float32
            x = x.view(np.uint16).astype(np.uint32) << 16
        state[name] = x.view(np.float32).reshape(info["shape"])
    return state

def load_tokenizer(path):
    # vocab.json writes each raw byte as a printable character (same trick as GPT-2), so undo that
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    to_byte = {chr(b): b for b in printable} | {chr(256+i): b for i, b in enumerate(others)}
    with open(path, encoding="utf-8") as f:
        ranks = {bytes(to_byte[c] for c in word): i for word, i in json.load(f).items()}
    pattern = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
    return tiktoken.Encoding("qwen", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})

# ---------------------------------------------------------------- transformer (shared by all three networks)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def silu(x):
    return x / (1 + np.exp(-x))

def rms_norm(x, scale, eps):
    return x / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + eps) * scale

def rope(x, theta):
    # rotary position: channels (i, i+half) form a 2d point, rotated by an angle that grows with time
    half = x.shape[1] // 2
    speed = theta ** (-np.arange(half) / half)  # first pairs spin fast, last pairs slowly
    angle = np.outer(np.arange(x.shape[0]), speed).astype(np.float32)
    a, b = x[:,:half], x[:,half:]
    return np.concatenate([a*np.cos(angle) - b*np.sin(angle), a*np.sin(angle) + b*np.cos(angle)], axis=1)

def transformer(x, state, prefix, n_layer, n_kv_head, theta, eps, window=None):
    n_head = 16
    sz = x.shape[0]
    inf = np.full((sz, sz), -np.inf, dtype=np.float32)
    mask = np.triu(inf, 1)  # can't look at the future
    if window:
        mask = mask + np.tril(inf, -window)  # nor further back than `window` steps

    for layer in range(n_layer):
        p = f"{prefix}layers.{layer}."
        x_orig = x
        x = rms_norm(x, state[p+"input_layernorm.weight"], eps)

        q = x @ state[p+"self_attn.q_proj.weight"].T
        k = x @ state[p+"self_attn.k_proj.weight"].T
        v = x @ state[p+"self_attn.v_proj.weight"].T

        head_sz = q.shape[1] // n_head
        x = []
        for i in range(n_head):
            j = i * n_kv_head // n_head  # grouped-query attention: neighbouring q heads share one k,v head
            q_ = q[:,head_sz*i:head_sz*(i+1)]
            k_ = k[:,head_sz*j:head_sz*(j+1)]
            v_ = v[:,head_sz*j:head_sz*(j+1)]

            if p+"self_attn.q_norm.weight" in state:  # not in the speech decoder
                q_ = rms_norm(q_, state[p+"self_attn.q_norm.weight"], eps)
                k_ = rms_norm(k_, state[p+"self_attn.k_norm.weight"], eps)

            x_ = rope(q_, theta) @ rope(k_, theta).T
            x_ = softmax(x_ / head_sz**0.5 + mask)
            x.append(x_ @ v_)

        x = np.concatenate(x, axis=1) @ state[p+"self_attn.o_proj.weight"].T
        x = x * state.get(p+"self_attn_layer_scale.scale", 1)  # only in the speech decoder
        x = x_orig + x

        x_orig = x
        x = rms_norm(x, state[p+"post_attention_layernorm.weight"], eps)
        gate = silu(x @ state[p+"mlp.gate_proj.weight"].T)
        x = (gate * (x @ state[p+"mlp.up_proj.weight"].T)) @ state[p+"mlp.down_proj.weight"].T
        x = x * state.get(p+"mlp_layer_scale.scale", 1)
        x = x_orig + x

    return rms_norm(x, state[prefix+"norm.weight"], eps)

# ---------------------------------------------------------------- speech decoder: codes -> waveform

def gelu(x):
    return 0.5 * x * (1 + np.vectorize(erf, otypes=[np.float32])(x / 2**0.5))

def layer_norm(x, scale, shift):
    x = x - np.mean(x, axis=1, keepdims=True)
    return x / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + 1e-6) * scale + shift

def snake(x, alpha, beta):
    # x plus a learned ripple per channel: a natural fit for periodic signals such as voices
    return x + np.sin(x * np.exp(alpha))**2 / np.exp(beta)

def conv(x, state, p, dilation=1):
    # y[t] = weighted sum of x[t], x[t-dilation], x[t-2*dilation] ... (past only, so zero-pad the start)
    weight, bias = state[p+"conv.weight"], state[p+"conv.bias"]
    c_out, c_in, kernel = weight.shape
    sz = x.shape[0]
    x = np.pad(x, (((kernel-1)*dilation, 0), (0, 0)))
    y = np.zeros((sz, c_out), dtype=np.float32)
    for k in range(kernel):
        x_ = x[k*dilation:k*dilation+sz]
        if c_in == 1:  # depthwise: each channel is filtered on its own
            y += x_ * weight[:,0,k]
        else:
            y += x_ @ weight[:,:,k].T
    return y + bias

def conv_upsample(x, state, p, stride):
    # transposed conv: each x[t] is "stamped" onto y[t*stride], y[t*stride+1] ... and overlaps add up
    weight, bias = state[p+"conv.weight"], state[p+"conv.bias"]
    c_in, c_out, kernel = weight.shape
    sz = x.shape[0]
    y = np.zeros((sz*stride + kernel, c_out), dtype=np.float32)
    for k in range(kernel):
        y[k:k+sz*stride:stride] += x @ weight[:,:,k]
    return y[:sz*stride] + bias

def speech_decoder(codes, state):
    # 1. codes -> vectors. Each of the 16 codebooks refines what the previous ones left over, so sum them
    x = 0
    for i in range(16):
        q = "decoder.quantizer.rvq_first." if i == 0 else "decoder.quantizer.rvq_rest."
        p = q + f"vq.layers.{max(i-1, 0)}._codebook."
        codebook = state[p+"embedding_sum"] / np.maximum(state[p+"cluster_usage"], 1e-5)[:,None]
        x = x + codebook[codes[:,i]] @ state[q+"output_proj.weight"][:,:,0].T

    # 2. let the frames look at each other
    x = conv(x, state, "decoder.pre_conv.")
    p = "decoder.pre_transformer."
    x = x @ state[p+"input_proj.weight"].T + state[p+"input_proj.bias"]
    x = transformer(x, state, p, n_layer=8, n_kv_head=16, theta=10000, eps=1e-5, window=72)
    x = x @ state[p+"output_proj.weight"].T + state[p+"output_proj.bias"]

    # 3. upsample 2 * 2 = 4x, each followed by a ConvNeXt block
    for i in range(2):
        x = conv_upsample(x, state, f"decoder.upsample.{i}.0.", stride=2)
        p = f"decoder.upsample.{i}.1."
        x_orig = x
        x = conv(x, state, p+"dwconv.")
        x = layer_norm(x, state[p+"norm.weight"], state[p+"norm.bias"])
        x = gelu(x @ state[p+"pwconv1.weight"].T + state[p+"pwconv1.bias"])
        x = x @ state[p+"pwconv2.weight"].T + state[p+"pwconv2.bias"]
        x = x_orig + x * state[p+"gamma"]

    # 4. upsample 8 * 5 * 4 * 3 = 480x while halving the channels: 1536 -> 768 -> 384 -> 192 -> 96
    x = conv(x, state, "decoder.decoder.0.")
    for i, stride in enumerate([8, 5, 4, 3]):
        p = f"decoder.decoder.{i+1}.block."
        x = snake(x, state[p+"0.alpha"], state[p+"0.beta"])
        x = conv_upsample(x, state, p+"1.", stride)
        for j, dilation in enumerate([1, 3, 9]):  # wider and wider view of the past
            p = f"decoder.decoder.{i+1}.block.{j+2}."
            x_orig = x
            x = snake(x, state[p+"act1.alpha"], state[p+"act1.beta"])
            x = conv(x, state, p+"conv1.", dilation)
            x = snake(x, state[p+"act2.alpha"], state[p+"act2.beta"])
            x = conv(x, state, p+"conv2.")
            x = x_orig + x

    # 5. 96 channels -> 1 waveform
    x = snake(x, state["decoder.decoder.5.alpha"], state["decoder.decoder.5.beta"])
    x = conv(x, state, "decoder.decoder.6.")
    return np.clip(x[:,0], -1, 1)

# ---------------------------------------------------------------- text -> codes -> speech

rng = np.random.default_rng(0)

def sample(logits, temperature=0.9, top_k=50):
    # draw from the 50 most likely codes (the official default) instead of always taking the argmax
    top = np.argsort(logits)[-top_k:]
    probs = softmax(logits[None,top] / temperature)[0]
    return int(rng.choice(top, p=probs))

def qwen3_tts(text, speaker="ryan", language="english", out="output.wav", max_frames=500):
    state = load_safetensors("model.safetensors")
    text_tokens = load_tokenizer("vocab.json").encode(text)

    def embed_text(ids):
        x = state["talker.model.text_embedding.weight"][ids]
        x = silu(x @ state["talker.text_projection.linear_fc1.weight"].T + state["talker.text_projection.linear_fc1.bias"])
        return x @ state["talker.text_projection.linear_fc2.weight"].T + state["talker.text_projection.linear_fc2.bias"]

    embed_code0 = state["talker.model.codec_embedding.weight"]

    # The prompt has a text track and an audio track, which are added together:
    #   text : <im_start> assistant \n | pad   pad       pad      pad       pad     bos | text... eos | pad
    #   audio:                         | think think_bos language think_eos speaker pad | pad ... pad | bos
    text_ids = [TEXT_PAD]*5 + [TEXT_BOS] + text_tokens + [TEXT_EOS] + [TEXT_PAD]
    code_ids = [THINK, THINK_BOS, LANGUAGE[language], THINK_EOS, SPEAKER[speaker], CODE_PAD]
    code_ids = code_ids + [CODE_PAD]*(len(text_tokens)+1) + [CODE_BOS]
    x = np.concatenate([embed_text([IM_START, ASSISTANT, NEWLINE]), embed_text(text_ids) + embed_code0[code_ids]])
    text_pad = embed_text([TEXT_PAD])

    frames = []
    for t in range(max_frames):
        # talker: predict code 0 of the next frame (roughly "which sound")
        h = transformer(x, state, "talker.model.", n_layer=28, n_kv_head=8, theta=1000000, eps=1e-6)[-1:]
        logits = (h @ state["talker.codec_head.weight"].T)[0]

        for c in set(frame[0] for frame in frames):  # repetition penalty: make used codes less likely
            logits[c] = logits[c] / 1.05 if logits[c] > 0 else logits[c] * 1.05
        eos = logits[CODE_EOS]
        logits[2048:] = -np.inf  # special codes are not sounds...
        if t >= 2:
            logits[CODE_EOS] = eos  # ...but "end of speech" is allowed, after 2 frames

        code = sample(logits)
        if code == CODE_EOS:
            break

        # code predictor: fill in codes 1..15 one by one (the finer details of the sound).
        # its sequence is [talker state, code 0, code 1, ...] and each code has its own embedding and head
        frame = [code]
        y = np.concatenate([h, embed_code0[[code]]])
        for i in range(15):
            p = "talker.code_predictor."
            h = transformer(y, state, p+"model.", n_layer=5, n_kv_head=8, theta=1000000, eps=1e-6)[-1]
            code = sample(h @ state[p+f"lm_head.{i}.weight"].T)
            frame.append(code)
            y = np.concatenate([y, state[p+f"model.codec_embedding.{i}.weight"][[code]]])

        # the finished frame (sum of its 16 code embeddings) is the talker's next input
        x = np.concatenate([x, np.sum(y[1:], axis=0, keepdims=True) + text_pad])
        frames.append(frame)
        print(f"{len(frames)*0.08:.2f}s", frame)

    audio = speech_decoder(np.array(frames), load_safetensors("speech_tokenizer/model.safetensors"))

    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # 16 bit
        f.setframerate(24000)
        f.writeframes((audio * 32767).astype(np.int16).tobytes())
    print(f"wrote {out}, {len(audio)/24000:.2f}s")

if __name__ == '__main__':
    qwen3_tts("Hello! I am a small neural network, written in numpy.")

