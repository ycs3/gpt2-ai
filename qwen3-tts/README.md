# Qwen3-TTS in numpy

Text to speech with [Qwen3-TTS 0.6B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice), written as one short numpy script: `qwen3_tts_basic.py`.

The code is meant for **learning, not speed**. There is no PyTorch: every step from text to waveform is visible, with simple matrix multiplications kept as they are, and attention heads and convolutions written out as loops.

```
text -> [talker, 28 layers] -> code 0 of each audio frame   (one frame = 80 ms of sound)
           ^        |
           |        v
           +- [code predictor, 5 layers] -> codes 1..15 of the same frame

all frames x 16 codes -> [speech decoder, 8 layers + convolutions] -> 24 kHz waveform
```

## Setup

You need Python 3.9 or newer, about 2.5 GB of disk space and about 7 GB of free memory. No GPU is needed.

```bash
pip install numpy tiktoken
```

Tested with Python 3.13, numpy 2.5.5 and tiktoken 0.14.0 on Linux.

Then download three files from Hugging Face (no login needed). Run these in the folder that contains `qwen3_tts_basic.py`:

```bash
curl -L -o model.safetensors https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main/model.safetensors
```

```bash
curl -L -o vocab.json https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main/vocab.json
```

```bash
curl -L --create-dirs -o speech_tokenizer/model.safetensors https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main/speech_tokenizer/model.safetensors
```

The folder should now look like this. The two weight files share a name, so check their sizes if you downloaded them by hand:

```
qwen3_tts_basic.py
model.safetensors                     1,811,626,576 bytes   talker + code predictor
vocab.json                                2,776,833 bytes   text tokenizer
speech_tokenizer/model.safetensors      682,293,092 bytes   speech decoder
```

## Usage

Run it from that folder:

```bash
python qwen3_tts_basic.py
```

This says "Hello! I am a small neural network, written in numpy." and saves it as `output.wav`. While it works, it prints one line per audio frame: the length so far, then the frame's 16 codes.

```
0.08s [1995, 2044, 657, 1840, 1425, 1746, 1751, 308, 360, 1974, 1265, 1974, 515, 343, 1845, 994]
0.16s [215, 1782, 1871, 1042, 550, 785, 853, 1215, 168, 1179, 743, 862, 706, 344, 82, 803]
...
wrote output.wav, 5.60s
```

To say something else, edit the call at the bottom of the script, or call it from your own code:

```python
from qwen3_tts_basic import qwen3_tts

qwen3_tts("Hola, ¿cómo estás?", speaker="serena", language="spanish", out="hola.wav")
```

| Argument | Default | Meaning |
|---|---|---|
| `text` | required | what to say |
| `speaker` | `"ryan"` | one of the voices below, in lower case |
| `language` | `"english"` | one of the languages below, in lower case |
| `out` | `"output.wav"` | output file (24 kHz, 16 bit, mono) |
| `max_frames` | `500` | upper limit on length; 500 frames = 40 seconds |

**Languages:** `english`, `chinese`, `japanese`, `korean`, `german`, `french`, `russian`, `portuguese`, `spanish`, `italian`

**Voices:** any voice can speak any language, but the model's authors recommend each voice's native one.

| Speaker | Voice | Native language |
|---|---|---|
| `ryan` | dynamic male, rhythmic | English |
| `aiden` | sunny American male | English |
| `vivian` | bright young female | Chinese |
| `serena` | warm, gentle young female | Chinese |
| `uncle_fu` | seasoned male, mellow | Chinese |
| `dylan` | youthful Beijing male | Chinese (Beijing dialect) |
| `eric` | lively Chengdu male | Chinese (Sichuan dialect) |
| `ono_anna` | playful female | Japanese |
| `sohee` | warm female | Korean |

### Getting a different take

Speech is sampled at random, but from a fixed seed, so running the script again repeats the same result. Change the seed for another reading of the same text:

```python
import numpy as np
import qwen3_tts_basic as tts

tts.rng = np.random.default_rng(1)
tts.qwen3_tts("Hello again!")
```

`temperature` and `top_k` are the defaults of `sample()` in the script. Lower values give safer, flatter speech; higher values give more variety and more mistakes.

### Chinese dialects

The official code switches Dylan and Eric to their dialects when they speak Chinese. This script does not do so by itself, but you can add the dialects as languages:

```python
import qwen3_tts_basic as tts

tts.LANGUAGE["sichuan_dialect"] = 2062
tts.LANGUAGE["beijing_dialect"] = 2074
tts.qwen3_tts("你好，很高兴认识你。", speaker="eric", language="sichuan_dialect")
```

## How it works

**1. Text to tokens** (`load_tokenizer`). The text is split into word pieces from `vocab.json`, as in GPT-2.

**2. Prompt** (`qwen3_tts`). The prompt has two tracks of equal length, one of text and one of audio codes. Their embeddings are added together. The audio track carries the language and the speaker:

```
text : <im_start> assistant \n | pad   pad       pad      pad       pad     bos | text... eos | pad
audio:                         | think think_bos language think_eos speaker pad | pad ... pad | bos
```

**3. Talker** (`transformer`, 28 layers). Like GPT-2, it predicts the next token from everything before it. Here a token is code 0 of the next 80 ms audio frame, roughly "which sound comes next". It stops when it predicts the end-of-speech code.

**4. Code predictor** (`transformer`, 5 layers). For each frame, it starts from the talker's final hidden state and code 0, then predicts codes 1 to 15 one at a time. These add the finer details. The 16 code embeddings are summed and become the talker's next input.

**5. Speech decoder** (`speech_decoder`). It turns the grid of codes into sound:

| Step | Array shape for `T` frames |
|---|---|
| look up each code in its codebook and add up the 16 results | `(T, 512)` |
| convolution, then an 8-layer transformer that sees 72 frames back | `(T, 1024)` |
| two 2x upsampling steps, each with a ConvNeXt block | `(4T, 1024)` |
| convolution, then 8x, 5x, 4x and 3x upsampling, each with three dilated convolution blocks | `(1920T, 96)` |
| final convolution, clipped to between -1 and 1 | `(1920T,)` |

1920 samples per frame at 24,000 samples per second is where the 80 ms comes from.

### Coming from GPT-2

One `transformer()` function serves all three networks. The differences from GPT-2 are:

| GPT-2 | Here | Function |
|---|---|---|
| learned position embeddings | rotary positions, applied to queries and keys | `rope` |
| layer norm | RMS norm (no mean subtraction, no shift) | `rms_norm` |
| one key/value head per query head | two query heads share one, in the talker and code predictor | `transformer` |
| GELU feed-forward | gated SiLU feed-forward | `silu` |
| argmax | random choice among the 50 most likely codes | `sample` |

### Where the parameters are

| Part | Parameters | Used here |
|---|---|---|
| talker | 453 M | yes |
| text embedding table | 311 M | yes |
| code predictor | 142 M | yes |
| speech decoder | 114 M | yes |
| speech encoder (audio to codes) | 56 M | no |

## Accuracy

Compared with the official `qwen-tts` 0.1.1 package running in float32:

| Check | Result |
|---|---|
| audio codes, always taking the most likely one | 400 of 400 identical (25 frames) |
| waveform from the same codes | largest difference 0.00005, on a scale of -1 to 1 |
| text tokens | identical on 4 test strings, including Chinese and Cyrillic |

With random sampling the results differ from the official package, because the random numbers differ.

## Limitations

- **Slow.** The 5.6 second example took about 75 seconds on two CPU threads. There is no KV cache, so the whole sequence is recomputed for every frame and each frame takes longer than the last. Adding a cache is a good exercise.
- **CustomVoice 0.6B only.** The Base model (voice cloning) also needs a speaker encoder, and the 1.7B models have different layer sizes.
- **One text at a time**, with no streaming.
- **Long audio.** Beyond 24 seconds the official package decodes in chunks and this script does not, so waveforms may differ slightly.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: ... 'model.safetensors'` | run the script from the folder that holds the weights |
| `KeyError: 'talker.model.codec_embedding.weight'` | the two `model.safetensors` files are swapped; compare the sizes above |
| `KeyError: 'Ryan'` | speaker and language names must be lower case |
| speech is cut off at 40 seconds | raise `max_frames` |
| the process is killed, or a `MemoryError` | free some memory; the example peaked at 6.6 GB |

## Credits

The model is by the Qwen team: [technical report](https://arxiv.org/abs/2601.15621), [official code](https://github.com/QwenLM/Qwen3-TTS), [weights](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) (Apache 2.0). The weights are not included here. The voice descriptions are adapted from the model card.
