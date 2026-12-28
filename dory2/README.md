# Dory2.0 4B in numpy

`dory2_basic.py` runs inference for
[nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
in about 230 lines of numpy. It is written to be read, not to be fast: simple steps are matmuls, and the
unusual ones are written out as loops.

## Requirements

- Python 3 with `numpy` and `tokenizers` (used only to turn text into token ids and back)
- About 8.3 GB of free disk space for the model files
- 16 GB of RAM recommended. The weights stay on disk and are converted to float32 as they are used.
- No GPU

```bash
pip install numpy tokenizers
```

## Download the model

Run these from the folder that contains `dory2_basic.py`. The script looks for the model files in the
folder you run it from.

| File | Size | Used for |
| --- | --- | --- |
| `config.json` | 1.8 KB | layer types, sizes, number of loops |
| `generation_config.json` | 145 B | end-of-text token ids |
| `model.safetensors.index.json` | 66 KB | list of weight files |
| `model-00001-of-00002.safetensors` | 5.3 GB | weights |
| `model-00002-of-00002.safetensors` | 2.9 GB | weights |
| `tokenizer.json` | 17 MB | tokenizer |

The script does not read `tokenizer_config.json`, `special_tokens_map.json` or `chat_template.jinja`.

### Option 1: Hugging Face command line

```bash
pip install huggingface_hub
```

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 config.json generation_config.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors tokenizer.json --local-dir .
```

No login is needed, but anonymous downloads can be rate limited. If that happens, run `hf auth login` first.

If the small files arrive but the large ones hang, your network may be blocking Hugging Face's Xet storage
hosts. Put `HF_HUB_DISABLE_XET=1` in front of the command to use ordinary downloads.

### Option 2: curl

```bash
for f in config.json generation_config.json model.safetensors.index.json tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  curl -fL -C - -O "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/main/$f"
done
```

If a download is interrupted, `-C -` resumes it when you run the command again.

### Check the download

```bash
ls -l *.safetensors
```

The sizes should be exactly 5344557240 and 2887939272 bytes.

## Run

```bash
python dory2_basic.py
```

It prints the whole text again after each new token:

```
The capital of France is Paris
The capital of France is Paris."
The capital of France is Paris." ->
```

It stops after 20 tokens, or earlier if the model produces an end-of-text token.

## Change the settings

There are no command-line options. Edit `dory2()` at the bottom of the script.

**Prompt.** Change `prompt`. Plain text is continued as is.

**Chat.** The model is tuned for chat, so questions work best in its chat format:

```python
prompt = "<|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n<think></think>"
```

This turns thinking off. To let the model reason first, end the prompt with `<think>\n` instead of
`<think></think>`, and allow many more tokens.

**Length.** Change `20` in `for _ in range(20)`.

**Number of loops.** The default is 4, from `config.json`. To change it, add this line after `cfg` is loaded:

```python
cfg["n_recurrent_loops"] = 2
```

Fewer loops are faster, usually at some cost in quality. The config lists 4 as the maximum.

**Sampling.** The script always picks the likeliest token. NVIDIA's defaults are temperature 1.0 and
top-p 0.95. For plain temperature sampling (without top-p), replace the `next_token` line with:

```python
temperature = 1.0
next_token = int(np.random.choice(len(logits[-1]), p=softmax(logits[-1].astype(np.float64) / temperature)))
```

## Speed

Measured on a 4-core CPU with 15 GB of RAM, for one new token after a 5-token prompt, with the weights
already cached in memory (one run each):

| Loops | Seconds per token |
| --- | --- |
| 4 (default) | about 16 to 20 |
| 2 | about 12 |
| 1 | about 9 |

- Every token recomputes the whole sequence, so tokens get slower as the text grows. There is no cache.
- The first token can take minutes while the weights are read from disk. Later ones are faster if there is
  enough free RAM for the operating system to keep the files cached.

## How the model works

```
tokens -> embed -> [14 input layers] -> [24 recurrent layers] x 4 loops -> [14 output layers] -> logits
```

Suggested reading order in `dory2_basic.py`:

| Function | What it does |
| --- | --- |
| `forward` | The whole model: input layers, loops, output layers |
| `run_layer` | One layer: normalize, adapt to the current loop, run one mixer, add the result back |
| `gated_delta_product` | Linear attention with a memory matrix per head: forget, write 3 key/value pairs, read |
| `attention` | Ordinary causal attention, where 3 query heads share each key/value head |
| `mlp` | Two matmuls with a squared ReLU between them |
| `loop_condition` | The vector that tells the shared layers which loop they are in |
| `load_file`, `State` | Read safetensors files and convert BF16 to float32 |

Main differences from GPT-2:

- Each layer does one job (gated delta product, attention or MLP).
- The 24 recurrent layers reuse the same weights on every loop.
- There is no positional embedding. Order comes from the gated delta product layers and the causal mask.
- Normalization is RMSNorm, and linear weights are stored as `[out, in]`, so they are transposed before use.

## What has been checked

- On the tiny random-weight test model in [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel), the
  logits match NVIDIA's reference values to about 2e-5, with 1 and 3 loops.
- All 774 tensor names in the released checkpoint match the ones the script expects.
- The full model runs and gives sensible text. Its logits have not been compared with another implementation.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `FileNotFoundError: config.json` | Run the script from the folder that holds the model files |
| Error while loading a `.safetensors` file | The download is probably incomplete. Check the sizes above |
| Looks stuck before the first token | Usually the weights being read from disk. Give it a few minutes |
| `data type 'bfloat16' not understood` | Comes from `safetensors.numpy`, which can't read BF16. Use the script's `load_file` |

## License

The model weights are covered by the [OpenMDW-1.1 license](https://openmdw.ai/license/1-1/).

