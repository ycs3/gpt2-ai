import json
import sys
import wave
from safetensors.numpy import load_file
import numpy as np

# Every x below has shape (time, features), so axis=1 is always the feature axis.

def softmax(x):
    max_x = np.max(x, axis=1, keepdims=True)
    e_x = np.exp(x - max_x)
    return (e_x / np.sum(e_x, axis=1, keepdims=True))

def layer_norm(x, scale, shift):
    x = (x - np.mean(x, axis=1, keepdims=True)) / np.sqrt(np.var(x, axis=1, keepdims=True) + 1e-5)
    x = (x*scale)+shift
    return x

def gelu(x):
    # Whisper uses the exact gelu, 0.5 * x * (1 + erf(x / sqrt(2))), not GPT-2's tanh version.
    # numpy has no erf, so use a classic polynomial fit (Abramowitz & Stegun 7.1.26, error < 2e-7)
    z = np.abs(x) / 2**0.5
    t = 1 / (1 + 0.3275911 * z)
    poly = t*(0.254829592 + t*(-0.284496736 + t*(1.421413741 + t*(-1.453152027 + t*1.061405429))))
    erf = np.sign(x) * (1 - poly * np.exp(-z**2))
    return 0.5 * x * (1 + erf)

def load_audio(path):
    with wave.open(path) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), "need 16 kHz mono 16-bit wav"
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return audio / 32768  # -1 to 1

def mel_filters():
    # 128 triangles, each averaging a band of the 201 fft frequencies (0, 40, 80, ... 8000 Hz).
    # The mel scale is linear up to 1000 Hz (mel 15) and logarithmic above, similar to hearing.
    def mel_to_hz(m):
        return m * 200 / 3 if m < 15 else 1000 * np.exp((m - 15) * np.log(6.4) / 27)

    max_mel = 15 + 27 * np.log(8000 / 1000) / np.log(6.4)
    edges = [mel_to_hz(m) for m in np.linspace(0, max_mel, 128 + 2)]

    filters = np.zeros((128, 201))
    for i in range(128):
        left, center, right = edges[i], edges[i+1], edges[i+2]
        for j in range(201):
            hz = j * 40
            rising = (hz - left) / (center - left)
            falling = (right - hz) / (right - center)
            filters[i,j] = max(0, min(rising, falling)) * 2 / (right - left)  # wide triangles are shorter
    return filters

def log_mel(audio):
    # Whisper always sees exactly 30 seconds: cut or pad with silence to 480000 samples
    audio = audio[:480000]
    audio = np.pad(audio, (0, 480000 - len(audio)))
    audio = np.pad(audio, 200, mode="reflect")  # so that frame t is centered on sample t*160

    # Spectrogram: every 10ms (160 samples), how much of each frequency is in a 25ms (400 sample) window?
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)  # hann: fade the edges to 0
    power = np.zeros((3000, 201))
    for t in range(3000):
        frame = audio[t*160:t*160+400] * window
        power[t] = np.abs(np.fft.rfft(frame)) ** 2

    x = power @ mel_filters().T  # (3000, 201) -> (3000, 128)
    x = np.log10(np.maximum(x, 1e-10))
    x = np.maximum(x, np.max(x) - 8)  # ignore anything 80 dB quieter than the loudest point
    return ((x + 4) / 4).astype(np.float32)

def conv1d(x, weight, bias, stride):
    # weight is (features_out, features_in, 3): one matrix for each of the 3 time steps in the kernel
    x = np.pad(x, ((1, 1), (0, 0)))  # a step of zeros before and after
    out = np.zeros(((len(x) - 3) // stride + 1, len(bias)), dtype=np.float32)
    for k in range(3):
        w = weight[:,:,k].T.copy()
        for t in range(len(out)):
            out[t] += x[t*stride+k] @ w
    return out + bias

def attention(x, context, state, p, causal=False):
    # Queries come from x; keys and values come from context.
    # Self attention: context is x. Cross attention: context is the encoded audio.
    q = x @ state[p+"q_proj.weight"].T + state[p+"q_proj.bias"]
    k = context @ state[p+"k_proj.weight"].T  # no bias on k
    v = context @ state[p+"v_proj.weight"].T + state[p+"v_proj.bias"]

    n_head = 20
    head_sz = 1280 // n_head
    x = []
    for i in range(n_head):
        q_ = q[:,head_sz*i:head_sz*(i+1)]
        k_ = k[:,head_sz*i:head_sz*(i+1)]
        v_ = v[:,head_sz*i:head_sz*(i+1)]

        x_ = q_ @ k_.T / head_sz**0.5
        if causal:  # hide the future
            x_ = x_ + np.triu(np.full(x_.shape, -np.inf, dtype=np.float32), 1)
        x_ = softmax(x_)
        x_ = x_ @ v_
        x.append(x_)

    x = np.concatenate(x, axis=1)
    return x @ state[p+"out_proj.weight"].T + state[p+"out_proj.bias"]

def mlp(x, state, p):
    x = x @ state[p+"fc1.weight"].T + state[p+"fc1.bias"]
    x = gelu(x)
    return x @ state[p+"fc2.weight"].T + state[p+"fc2.bias"]

def encoder(x, state):
    # (3000, 128) mel frames -> (1500, 1280) audio features, one per 20ms
    p = "model.encoder."
    x = gelu(conv1d(x, state[p+"conv1.weight"], state[p+"conv1.bias"], stride=1))
    x = gelu(conv1d(x, state[p+"conv2.weight"], state[p+"conv2.bias"], stride=2))
    x = x + state[p+"embed_positions.weight"]

    for layer in range(32):
        p = f"model.encoder.layers.{layer}."
        h = layer_norm(x, state[p+"self_attn_layer_norm.weight"], state[p+"self_attn_layer_norm.bias"])
        x = x + attention(h, h, state, p+"self_attn.")

        h = layer_norm(x, state[p+"final_layer_norm.weight"], state[p+"final_layer_norm.bias"])
        x = x + mlp(h, state, p)

    return layer_norm(x, state["model.encoder.layer_norm.weight"], state["model.encoder.layer_norm.bias"])

def decoder(tokens, audio, state):
    # GPT-2, plus a cross attention step in each layer that looks at the audio
    x = state["model.decoder.embed_tokens.weight"][tokens]
    x = x + state["model.decoder.embed_positions.weight"][:len(tokens)]

    for layer in range(4):
        p = f"model.decoder.layers.{layer}."
        h = layer_norm(x, state[p+"self_attn_layer_norm.weight"], state[p+"self_attn_layer_norm.bias"])
        x = x + attention(h, h, state, p+"self_attn.", causal=True)

        h = layer_norm(x, state[p+"encoder_attn_layer_norm.weight"], state[p+"encoder_attn_layer_norm.bias"])
        x = x + attention(h, audio, state, p+"encoder_attn.")

        h = layer_norm(x, state[p+"final_layer_norm.weight"], state[p+"final_layer_norm.bias"])
        x = x + mlp(h, state, p)

    x = layer_norm(x, state["model.decoder.layer_norm.weight"], state["model.decoder.layer_norm.bias"])
    return x @ state["model.decoder.embed_tokens.weight"].T  # (time, 51866) logits

def decode_text(tokens, vocab):
    # vocab.json stores each byte as a visible character: printable bytes are themselves,
    # and the rest (space, newline, ...) are numbered from chr(256), so " the" is "Ġthe"
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    to_byte = {chr(b): b for b in printable} | {chr(256+i): b for i, b in enumerate(others)}

    text = "".join(vocab[t] for t in tokens if t in vocab)  # special tokens are not in vocab.json
    return bytes([to_byte[c] for c in text]).decode("utf-8", errors="replace")

def whisper(path):
    vocab = {i: s for s, i in json.load(open("vocab.json", encoding="utf-8")).items()}
    state = load_file("model.safetensors")
    state = {k: v.astype(np.float32) for k, v in state.items()}  # float16 matmuls are very slow in numpy

    audio = encoder(log_mel(load_audio(path)), state)  # only needs to run once

    # <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>
    # Other languages: see lang_to_id in generation_config.json. To translate to English: 50359
    tokens = [50258, 50259, 50360, 50364]

    while len(tokens) < 448:  # the decoder has 448 positions
        logits = decoder(tokens, audio, state)
        next_token = int(np.argmax(logits[-1]))
        if next_token == 50257:  # <|endoftext|>
            break

        tokens.append(next_token)
        print(decode_text(tokens, vocab))

if __name__ == '__main__':
    whisper(sys.argv[1] if len(sys.argv) > 1 else "0.wav")
