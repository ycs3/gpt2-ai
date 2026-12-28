# whisper_basic

Speech to text with [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (809M parameters), written in plain numpy for learning. It is one short file, meant to be read from top to bottom. Clarity comes before speed: simple steps are matmuls, and the more complicated ones are written as for loops.

## Usage

Install the two dependencies (`safetensors` is only used to read the weights file):
```
pip install numpy safetensors
```

Download the weights, vocabulary and a sample recording into the current folder (about 1.6 GB):
```
sh download.sh
```

Transcribe the sample. The text is printed again each time a token is added:
```
python whisper_basic.py 0.wav
```
```
 after
 after early
 after early night
 ...
 after early nightfall the yellow lamps would light up here and there the squalid quarter of the brothels
```

This takes about 20 seconds on 4 CPU cores and needs about 5 GB of RAM.

### Your own audio

The input must be a 16 kHz mono 16-bit wav. Convert anything else with ffmpeg:
```
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le audio.wav
python whisper_basic.py audio.wav
```

### Other languages

The language is the second token of the prompt in `whisper()`:
```python
# <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>
tokens = [50258, 50259, 50360, 50364]
```
Replace `50259` (English) with, for example, `50260` Chinese, `50261` German, `50262` Spanish, `50265` French or `50266` Japanese. The full list is `lang_to_id` in [generation_config.json](https://huggingface.co/openai/whisper-large-v3-turbo/blob/main/generation_config.json).

## Files

| File | From | Purpose |
|---|---|---|
| `whisper_basic.py` | this folder | The model |
| `download.sh` | this folder | Downloads the three files below |
| `model.safetensors` | `openai/whisper-large-v3-turbo` | Weights, stored as float16 |
| `vocab.json` | `openai/whisper-large-v3-turbo` | Turns token ids into text |
| `0.wav` | `csukuangfj/sherpa-onnx-whisper-turbo` | 7 second sample recording |

## How it works

| Step | Function | Output shape |
|---|---|---|
| Read the wav, cut or pad to 30 seconds | `load_audio`, `log_mel` | (480000,) |
| Spectrogram: loudness of 128 pitch bands every 10 ms | `log_mel` | (3000, 128) |
| Two convolutions; the second halves the time steps | `conv1d` | (1500, 1280) |
| 32 encoder layers: self attention, mlp | `encoder` | (1500, 1280) |
| 4 decoder layers: self attention, cross attention, mlp | `decoder` | (tokens, 1280) |
| Score every token in the vocabulary | `decoder` | (tokens, 51866) |
| Append the best token, repeat until `<\|endoftext\|>` | `whisper` | |

The encoder runs once per recording. The decoder runs once per new token.

### Compared to GPT-2

The decoder is nearly GPT-2, so [gpt2_basic.py](https://github.com/ycs3/gpt2_ai/blob/main/gpt2/gpt2_basic.py) is a good place to start. The differences:

- **Cross attention:** each decoder layer has an extra attention step where the queries come from the text, and the keys and values come from the encoded audio.
- **No causal mask in the encoder:** all the audio is available at once, so every time step can look at every other.
- **Weight layout:** linear weights are stored as (out, in), so they are used as `x @ W.T`. GPT-2 stores them as (in, out).
- **Separate q, k and v:** GPT-2 packs them into one `c_attn` matrix. Here each has its own, and k has no bias.
- **Exact gelu:** GPT-2 uses a tanh approximation. Whisper uses the version with `erf`, which numpy does not have, so `gelu` includes a short polynomial fit for it.

## Limitations

- Only the first 30 seconds of the recording are transcribed.
- No timestamps, and no automatic language detection.
- No translation. The turbo model was [not trained for it](https://github.com/openai/whisper#command-line-usage).
- Always picks the most likely token (greedy decoding), without the retries and token filters of the official code.
- No key/value cache, so the decoder recomputes every token at each step.

## Accuracy

Checked against the Hugging Face `transformers` implementation (float32, greedy decoding) on three English recordings: the output tokens were identical, and the logits differed by less than 0.0004. Japanese and Chinese were each tried on one recording and gave sensible transcripts, but were not compared with the reference.

The sample comes out without capitals or punctuation. That is the model's own output, and the reference gives the same text. Other recordings do get punctuation.
