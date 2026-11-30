import os
import sys
import math
import time
import requests
import torch
import numpy as np
from PIL import Image

from core.nafnet import NAFNet
from core.swinir import SwinIR

MODEL_REGISTRY = {
    "swinir_denoise": {
        "name": "SwinIR Color Denoise (Smooth Noise & Grain)",
        "filename": "SwinIR-M_colorDN_noise15.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/005_colorDN_DFWB_s128w8_SwinIR-M_noise15.pth",
        "type": "swinir",
        "description": "Transformer-based noise reduction. Smooths out grain and artifacts across asphalt, sky, and textures."
    },
    "nafnet_deblur": {
        "name": "NAFNet Motion Deblur (Sharpen Details & Edges)",
        "filename": "NAFNet-GoPro-width64.pth",
        "url": "https://huggingface.co/mikestealth/nafnet-models/resolve/main/NAFNet-GoPro-width64.pth",
        "type": "nafnet",
        "description": "Recovers motion blur and shutter softness. Sharpens facial features, helmet, spokes, and fine edges. (Does NOT smooth noise)."
    }
}

_LOADED_MODELS = {}

def get_device_info():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return "cuda", name, round(vram_gb, 1)
    return "cpu", "CPU", 0.0

def get_optimal_tile_size(model_type, vram_gb):
    if vram_gb >= 16:  # e.g. RTX 3090, 4090
        if model_type == "nafnet":
            return 2048, 128
        else:
            return 1024, 96
    else:  # e.g. 8GB VRAM (RTX 2080, 3070)
        if model_type == "nafnet":
            return 1280, 128
        else:
            return 512, 64

def ensure_model_weights(model_key, models_dir):
    meta = MODEL_REGISTRY[model_key]
    weights_path = os.path.join(models_dir, meta["filename"])
    if os.path.exists(weights_path) and os.path.getsize(weights_path) > 1000000:
        return weights_path

    os.makedirs(models_dir, exist_ok=True)
    url = meta["url"]
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, stream=True, headers=headers)
    r.raise_for_status()
    with open(weights_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return weights_path

def load_model(model_key, models_dir, device="cuda"):
    if model_key in _LOADED_MODELS:
        return _LOADED_MODELS[model_key]

    weights_path = ensure_model_weights(model_key, models_dir)
    meta = MODEL_REGISTRY[model_key]

    if meta["type"] == "nafnet":
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("params", ckpt.get("params_ema", ckpt))
        cleaned = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

        width = cleaned["intro.weight"].shape[0]
        enc_counts = {}
        for k in cleaned.keys():
            if k.startswith("encoders."):
                p = k.split(".")
                enc_counts[int(p[1])] = max(enc_counts.get(int(p[1]), -1), int(p[2]))
        enc_blks = [enc_counts[i] + 1 for i in range(max(enc_counts.keys()) + 1)]

        middle_blks = [int(k.split(".")[1]) for k in cleaned.keys() if k.startswith("middle_blks.")]
        middle_blk = max(middle_blks) + 1 if middle_blks else 0

        dec_counts = {}
        for k in cleaned.keys():
            if k.startswith("decoders."):
                p = k.split(".")
                dec_counts[int(p[1])] = max(dec_counts.get(int(p[1]), -1), int(p[2]))
        dec_blks = [dec_counts[i] + 1 for i in range(max(dec_counts.keys()) + 1)]

        model = NAFNet(img_channel=3, width=width, middle_blk_num=middle_blk,
                       enc_blk_nums=enc_blks, dec_blk_nums=dec_blks)
        model.load_state_dict(cleaned, strict=True)
    elif meta["type"] == "swinir":
        model = SwinIR(upscale=1, in_chans=3, img_size=128, window_size=8,
                       img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180,
                       num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2, upsampler='',
                       resi_connection='1conv')
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("params", ckpt)
        model.load_state_dict(sd, strict=True)
    else:
        raise ValueError(f"Unknown model type {meta['type']}")

    model.to(device)
    model.eval()
    _LOADED_MODELS[model_key] = model
    return model

def restore_image(pil_img, model_key, models_dir, tile_size=None, tile_overlap=None, progress_callback=None):
    device, _, vram = get_device_info()
    meta = MODEL_REGISTRY[model_key]
    model = load_model(model_key, models_dir, device)

    if tile_size is None or tile_overlap is None:
        def_tile, def_overlap = get_optimal_tile_size(meta["type"], vram)
        tile_size = tile_size or def_tile
        tile_overlap = tile_overlap or def_overlap

    # Ensure multiple of 8 for SwinIR
    if meta["type"] == "swinir":
        tile_size = (tile_size // 8) * 8
        tile_overlap = (tile_overlap // 8) * 8

    raw_rgb = pil_img.convert("RGB")
    W, H = raw_rgb.size
    img_np = np.array(raw_rgb).astype(np.float32) / 255.0
    inp_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)

    t_h = min(tile_size, H)
    t_w = min(tile_size, W)
    if meta["type"] == "swinir":
        t_h = (t_h // 8) * 8
        t_w = (t_w // 8) * 8

    is_cuda = (device == "cuda")
    cuda_major = torch.cuda.get_device_capability()[0] if is_cuda else 0

    def run_forward(tile):
        if not is_cuda:
            return model(tile).cpu()
        if meta["type"] == "nafnet":
            with torch.autocast("cuda", dtype=torch.float16):
                return model(tile).float().cpu()
        elif cuda_major >= 8:  # Ampere/Ada/Hopper (RTX 3090, 4090)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(tile).float().cpu()
        else:  # Turing / older (RTX 2080)
            return model(tile).float().cpu()

    if H == t_h and W == t_w:
        with torch.inference_mode():
            out = run_forward(inp_tensor.to(device))
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        out_np = out.squeeze(0).permute(1, 2, 0).numpy()
        return np.clip(out_np * 255.0 + 0.5, 0, 255).astype(np.uint8)

    stride_h = max(8 if meta["type"] == "swinir" else 1, t_h - tile_overlap)
    stride_w = max(8 if meta["type"] == "swinir" else 1, t_w - tile_overlap)

    h_starts = list(range(0, H - t_h + 1, stride_h))
    if len(h_starts) == 0 or h_starts[-1] != H - t_h:
        h_starts.append(H - t_h)

    w_starts = list(range(0, W - t_w + 1, stride_w))
    if len(w_starts) == 0 or w_starts[-1] != W - t_w:
        w_starts.append(W - t_w)

    total_tiles = len(h_starts) * len(w_starts)
    out = torch.zeros((1, 3, H, W), dtype=torch.float32)
    weight = torch.zeros((1, 1, H, W), dtype=torch.float32)

    w_h = torch.ones(t_h, dtype=torch.float32)
    if tile_overlap > 0:
        ramp = 0.5 * (1 - torch.cos(torch.linspace(0, math.pi, tile_overlap)))
        w_h[:tile_overlap] = ramp
        w_h[-tile_overlap:] = torch.flip(ramp, dims=[0])

    w_w = torch.ones(t_w, dtype=torch.float32)
    if tile_overlap > 0:
        ramp = 0.5 * (1 - torch.cos(torch.linspace(0, math.pi, tile_overlap)))
        w_w[:tile_overlap] = ramp
        w_w[-tile_overlap:] = torch.flip(ramp, dims=[0])

    base_weight = (w_h.unsqueeze(1) * w_w.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

    tile_idx = 0
    with torch.inference_mode():
        for top in h_starts:
            bottom = top + t_h
            for left in w_starts:
                right = left + t_w
                tile_idx += 1

                tile_in = inp_tensor[:, :, top:bottom, left:right].to(device)
                tile_out = run_forward(tile_in)

                curr_w = base_weight.clone()
                if top == 0:
                    curr_w[:, :, :tile_overlap, :] = 1.0
                if bottom == H:
                    curr_w[:, :, -tile_overlap:, :] = 1.0
                if left == 0:
                    curr_w[:, :, :, :tile_overlap] = 1.0
                if right == W:
                    curr_w[:, :, :, -tile_overlap:] = 1.0

                out[:, :, top:bottom, left:right] += tile_out * curr_w
                weight[:, :, top:bottom, left:right] += curr_w

                if progress_callback:
                    progress_callback(tile_idx, total_tiles)

    out = out / torch.clamp(weight, min=1e-6)
    out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    out_np = out.squeeze(0).permute(1, 2, 0).numpy()
    return np.clip(out_np * 255.0 + 0.5, 0, 255).astype(np.uint8)

def blend_images(orig_np, ai_np, amount_pct):
    alpha = float(amount_pct) / 100.0
    if alpha <= 0.0:
        return orig_np
    if alpha >= 1.0:
        return ai_np
    blended = (1.0 - alpha) * orig_np.astype(np.float32) + alpha * ai_np.astype(np.float32)
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)
