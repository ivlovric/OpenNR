#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
make_kstyle.py - offline generator for OpenNR Diffuser style presets (.kstyle).

A .kstyle file is the text conditioning of FLUX.2 Klein, precomputed for one prompt:
the Qwen3-4B text encoder hidden states from layers 9, 18 and 27 (concatenated to
512 x 7680), projected by Klein's context_embedder to 512 x 3072 and stored as raw
little-endian IEEE FP16 with no header (exactly 3,145,728 bytes). OpenNR loads
styles/<name>.kstyle directly, so custom styles need no retraining and no GPU.

Runs on the CPU only. On first run it downloads the public (ungated)
black-forest-labs/FLUX.2-klein-4B text encoder + tokenizer (about 8 GB) into the
standard Hugging Face cache (HF_HOME or --cache-dir), plus only the 47 MB
context_embedder tensor from the transformer file (HTTP range request, the full
7.8 GB transformer is never downloaded). No model weights are part of this repository.

Install (CPU):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers safetensors huggingface_hub

Examples:
    python tools/make_kstyle.py --list-presets
    python tools/make_kstyle.py --prompt "Re-render this scene as a neon cyberpunk night scene, glowing magenta and cyan neon signs, wet reflective streets, preserving exact geometry, objects, and text." --out neon_cyberpunk.kstyle
    python tools/make_kstyle.py --preset cinematic_noir --out cinematic_noir.kstyle --verify path/to/styles/cinematic_noir.kstyle

Copy the resulting .kstyle file into the styles/ folder of the installed Diffuser
model package (models/linalg/<package>/styles/). It appears in the Diffuser style
dropdown under its file name.
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.request

REPO_DEFAULT = "black-forest-labs/FLUX.2-klein-4B"
TRANSFORMER_FILE = "transformer/diffusion_pytorch_model.safetensors"
SEQ_LEN = 512
HIDDEN_LAYERS = (9, 18, 27)  # same layers diffusers Flux2KleinPipeline.encode_prompt uses
TXT_DIM = 3072
KSTYLE_BYTES = SEQ_LEN * TXT_DIM * 2

PRESETS = {
    "game_faithful": (
        "Photorealistic rendering with realistic PBR materials, fine surface micro-detail, and physically accurate "
        "local reflections and contact shadows. Strictly preserve the exact geometry, camera framing, original "
        "exposure, overall brightness, dark shadows, and original surface colors."
    ),
    "realistic": (
        "photorealistic render, realistic global illumination, soft contact shadows, ambient occlusion, natural "
        "light bounce, physically based materials, high detail"
    ),
    "cinematic_noir": (
        "Re-render this scene in moody high-contrast neo-noir cinematic lighting, deep dark shadows, dramatic wet "
        "specular reflections, cool cyan and amber neon accents, preserving exact geometry, objects, and text."
    ),
    "golden_hour": (
        "Re-render this scene in warm natural golden-hour sunset sunlight streaming through the interior, soft warm "
        "bounce global illumination, realistic sunlit dust and shadows, preserving exact geometry, objects, and text."
    ),
    "anime_cel": (
        "Re-render this scene as a detailed modern Japanese anime film still with crisp cel-shaded lighting, vibrant "
        "painted textures, clean ink-like edges, preserving exact geometry, layout, and composition."
    ),
}


def log(*a):
    print(*a, flush=True)


def resolve_model_dir(args):
    """Return a directory that contains text_encoder/ and tokenizer/."""
    if args.local_dir:
        for cand in (args.local_dir, os.path.join(args.local_dir, "snapshots")):
            if os.path.isdir(os.path.join(args.local_dir, "text_encoder")):
                return args.local_dir
        raise SystemExit(f"--local-dir {args.local_dir} does not contain text_encoder/")
    from huggingface_hub import snapshot_download
    log(f"Resolving {args.repo} text encoder + tokenizer (downloads about 8 GB on first run)...")
    return snapshot_download(
        args.repo,
        cache_dir=args.cache_dir,
        allow_patterns=["text_encoder/*", "tokenizer/*"],
    )


def _range_get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"server did not honour the range request (HTTP {r.status})")
        return r.read()


def load_context_embedder(args, model_dir):
    """Load Klein's context_embedder.weight (3072 x 7680 BF16) without fetching the whole transformer."""
    import torch
    from safetensors import safe_open

    # Local copies first: a local model dir, or an already downloaded transformer file in the HF cache.
    local_candidates = []
    if args.local_dir:
        local_candidates.append(os.path.join(args.local_dir, TRANSFORMER_FILE))
    local_candidates.append(os.path.join(model_dir, TRANSFORMER_FILE))
    for p in local_candidates:
        if os.path.isfile(p):
            with safe_open(p, framework="pt") as f:
                if "context_embedder.weight" in f.keys():
                    w = f.get_tensor("context_embedder.weight")
                    if w.dtype == torch.bfloat16:
                        return w

    cache_root = args.cache_dir or os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    cache_file = os.path.join(cache_root, "opennr_kstyle", "context_embedder_bf16.bin")
    if os.path.isfile(cache_file) and os.path.getsize(cache_file) == TXT_DIM * 7680 * 2:
        raw = open(cache_file, "rb").read()
    else:
        url = f"https://huggingface.co/{args.repo}/resolve/main/{TRANSFORMER_FILE}"
        log("Fetching Klein context_embedder (47 MB range request)...")
        hlen = struct.unpack("<Q", _range_get(url, 0, 7))[0]
        header = json.loads(_range_get(url, 8, 8 + hlen - 1))
        info = header.get("context_embedder.weight")
        if info is None or info["dtype"] != "BF16" or info["shape"] != [TXT_DIM, 7680]:
            raise SystemExit(f"unexpected context_embedder layout in {args.repo}: {info}")
        s, e = info["data_offsets"]
        base = 8 + hlen
        raw = _range_get(url, base + s, base + e - 1)
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "wb") as f:
            f.write(raw)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(TXT_DIM, 7680)


def encode_prompt(model_dir, prompt, dtype):
    """Reproduce Flux2KleinPipeline._get_qwen3_prompt_embeds with standard transformers."""
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=SEQ_LEN)
    n_tok = int(inputs["attention_mask"].sum())

    log("Loading Qwen3-4B text encoder on CPU...")
    model = Qwen3ForCausalLM.from_pretrained(
        os.path.join(model_dir, "text_encoder"), dtype=dtype
    ).to("cpu").eval()

    with torch.no_grad():
        output = model(
            input_ids=inputs["input_ids"].to("cpu"),
            attention_mask=inputs["attention_mask"].to("cpu"),
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[k] is the output of decoder layer k-1 (index 0 = token embeddings)
        out = torch.stack([output.hidden_states[k] for k in HIDDEN_LAYERS], dim=1)  # (1, 3, 512, 2560)
        bsz, n, s, d = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(bsz, s, n * d)  # (1, 512, 7680)
    del model
    return prompt_embeds, n_tok


def project(prompt_embeds, ce_weight):
    import torch
    e = prompt_embeds.to(torch.bfloat16)
    o = torch.nn.functional.linear(e, ce_weight.to(torch.bfloat16)).float()[0]
    return o.numpy().astype("<f2")


def verify(path_new, path_ref):
    import numpy as np
    a = open(path_new, "rb").read()
    b = open(path_ref, "rb").read()
    log(f"verify: {path_new} ({len(a)} B) vs {path_ref} ({len(b)} B)")
    if len(a) != KSTYLE_BYTES or len(b) != KSTYLE_BYTES:
        log(f"verify: size mismatch, expected {KSTYLE_BYTES} B")
        return False
    x = np.frombuffer(a, dtype="<f2").astype(np.float64)
    y = np.frombuffer(b, dtype="<f2").astype(np.float64)
    d = np.abs(x - y)
    cos = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
    log(f"verify: byte_identical={a == b} max_abs_diff={d.max():.6f} mean_abs_diff={d.mean():.6f} cosine={cos:.6f}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Generate an OpenNR Diffuser .kstyle style preset from a text prompt (CPU only).")
    ap.add_argument("--prompt", help="text prompt describing the style")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="use the prompt of a shipped style instead of --prompt")
    ap.add_argument("--list-presets", action="store_true", help="print the shipped style prompts and exit")
    ap.add_argument("--out", help="output .kstyle path")
    ap.add_argument("--repo", default=REPO_DEFAULT, help=f"Hugging Face repo with the Klein text encoder (default {REPO_DEFAULT})")
    ap.add_argument("--cache-dir", default=None, help="download cache directory (default: HF_HOME or the Hugging Face default)")
    ap.add_argument("--local-dir", default=None, help="local FLUX.2-klein-4B folder with text_encoder/ and tokenizer/ (offline)")
    ap.add_argument("--device", default="cpu", choices=["cpu"], help="only cpu is supported")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="CPU compute dtype (default bfloat16)")
    ap.add_argument("--verify", default=None, help="existing .kstyle to compare the output against")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (default: torch default)")
    args = ap.parse_args()

    if args.list_presets:
        for k in PRESETS:
            print(f"{k}: {PRESETS[k]}")
        return 0
    if not args.out:
        ap.error("--out is required")
    if (args.prompt is None) == (args.preset is None):
        ap.error("give exactly one of --prompt or --preset")
    prompt = args.prompt if args.prompt is not None else PRESETS[args.preset]

    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    t0 = time.time()
    model_dir = resolve_model_dir(args)
    ce = load_context_embedder(args, model_dir)
    log(f"Encoding prompt on CPU ({args.dtype}): {prompt}")
    emb, n_tok = encode_prompt(model_dir, prompt, dtype)
    proj = project(emb, ce)
    assert proj.shape == (SEQ_LEN, TXT_DIM), proj.shape
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    np.ascontiguousarray(proj).tofile(args.out)
    size = os.path.getsize(args.out)
    log(f"wrote {args.out}: {SEQ_LEN}x{TXT_DIM} fp16, {size} B, prompt tokens {n_tok}, {time.time() - t0:.1f} s")
    if size != KSTYLE_BYTES:
        return 1
    if args.verify:
        verify(args.out, args.verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
