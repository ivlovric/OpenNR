# Creating Custom Diffuser Styles (`.kstyle`)

This guide explains how to create your own **OpenNR Diffuser v1** style presets offline with `tools/make_kstyle.py`. No GPU is required, and no model weights are stored in this repository.

## 1. What a `.kstyle` File Is
- A `.kstyle` file is the FLUX.2 Klein text conditioning for one prompt, precomputed ahead of time.
- The Qwen3-4B text encoder produces hidden states from layers 9, 18 and 27, which are concatenated to `512 x 7680`. Klein's `context_embedder` then projects them to `512 x 3072`.
- The file is raw little-endian IEEE FP16 with no header, exactly **3,145,728 bytes**. The plugin checks this size when it loads `styles/*.kstyle`.
- Because the embedding is precomputed, switching styles in-game does not run the text encoder, and a new style needs no retraining.

## 2. Install (CPU)
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers safetensors huggingface_hub
```

## 3. Download
On the first run the script downloads the text encoder and tokenizer from the public, ungated Hugging Face repository [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B):
- `text_encoder/` and `tokenizer/`, about **8 GB**, stored in the standard Hugging Face cache (`HF_HOME`, or `--cache-dir`).
- `context_embedder.weight` only, **47 MB**, read with an HTTP range request from `transformer/diffusion_pytorch_model.safetensors`. The full 7.8 GB transformer is not downloaded.

For offline use, pass `--local-dir` pointing at a local copy of that repository that contains `text_encoder/` and `tokenizer/`.

## 4. Generate a Style
```powershell
python tools/make_kstyle.py --list-presets
python tools/make_kstyle.py --prompt "Re-render this scene as a neon cyberpunk night scene with glowing magenta, cyan and electric blue neon signs, rain-slick reflective streets, vivid holographic accents and deep blue shadows, preserving exact geometry, objects, and text." --out neon_cyberpunk.kstyle
python tools/make_kstyle.py --preset cinematic_noir --out cinematic_noir.kstyle --verify path/to/styles/cinematic_noir.kstyle
```

| Option | Meaning |
|---|---|
| `--prompt` | Text prompt that describes the style. Use exactly one of `--prompt` or `--preset`. |
| `--preset` | Use the prompt of a shipped style: `game_faithful`, `realistic`, `cinematic_noir`, `golden_hour`, `anime_cel`. |
| `--out` | Output `.kstyle` path. The file name becomes the style name in the dropdown. |
| `--list-presets` | Print the shipped style prompts and exit. |
| `--verify` | Compare the generated file with an existing `.kstyle` (size, max absolute difference, cosine similarity). |
| `--repo`, `--cache-dir`, `--local-dir` | Model source and cache locations. |
| `--dtype` | CPU compute dtype, `bfloat16` (default) or `float32`. |
| `--device` | `cpu` only. |

On a desktop CPU one style takes roughly 15 seconds once the model is cached. The encoder needs about 8 GB of RAM in `bfloat16`.

## 5. Install the Style
Copy the `.kstyle` file into the `styles/` folder of the installed Diffuser model package (`models/linalg/<package>/styles/`). It appears in the Diffuser style dropdown under its file name. Do not name it `game_faithful.kstyle` unless you intend to replace the **Game faithful** baseline, because the Style Strength slider blends every other style against that baseline.

## 6. Notes
- The shipped styles were encoded with the 4-bit quantized text encoder used during development. This script uses the public BF16 text encoder, so a regenerated shipped style is very close but not byte-identical: cosine similarity about **0.998** over the prompt tokens.
- Prompts that describe a re-render and ask to preserve geometry, objects and text behave most like the shipped styles.
