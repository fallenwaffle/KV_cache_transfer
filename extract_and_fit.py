import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import gc
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file

SRC_MODEL = "Qwen/Qwen3-1.7B"
TGT_MODEL = "Qwen/Qwen3-4B"
DATA_DIR = Path("data")
OUT_DIR = Path("cache")
OUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda"
DTYPE = torch.bfloat16
TOP_K = 8            # Number of source layers selected per target layer
RIDGE_ALPHA = 1e-2   # L2 regularization strength
BATCH_SEQS = 4       # Increase if VRAM allows

def load_seqs(path: Path, limit: int | None = None):
    seqs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            seqs.append(json.loads(line)["input_ids"])
            if limit and len(seqs) >= limit:
                break
    return torch.tensor(seqs, dtype=torch.long)

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope_inverse(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # k: (batch, kv_heads, seq_len, head_dim)
    # cos, sin: (batch, seq_len, head_dim) -> unsqueeze head dim
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (k * cos) - (rotate_half(k) * sin)

@torch.no_grad()
def extract_unrotated_kv(model_id: str, token_seqs: torch.Tensor, desc: str):
    print(f"\n[{desc}] Loading {model_id} in {DTYPE}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=DTYPE,
        device_map=DEVICE,
        use_kernels=False,
    )
    model.eval()
    num_layers = model.config.num_hidden_layers
    kv_heads = model.config.num_key_value_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # Pre-allocate on CPU RAM in bfloat16 to keep VRAM low
    n_seqs, seq_len = token_seqs.shape
    total_tokens = n_seqs * seq_len
    flat_k = torch.empty((num_layers, total_tokens, kv_heads * head_dim), dtype=torch.bfloat16, device="cpu")
    flat_v = torch.empty((num_layers, total_tokens, kv_heads * head_dim), dtype=torch.bfloat16, device="cpu")

    # Precompute RoPE cos/sin for seq_len
    pos_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    dummy = torch.empty((1, seq_len, head_dim), dtype=DTYPE, device=DEVICE)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)

    idx = 0
    for start in range(0, n_seqs, BATCH_SEQS):
        batch = token_seqs[start : start + BATCH_SEQS].to(DEVICE)
        bsz = batch.shape[0]
        out = model(input_ids=batch, use_cache=True)
        cache = out.past_key_values

        for layer_i in range(num_layers):
            k_layer = cache.layers[layer_i].keys
            v_layer = cache.layers[layer_i].values
            k_unrot = apply_rope_inverse(k_layer, cos, sin)
            # Flatten to (bsz * seq_len, kv_heads * head_dim)
            k_flat = k_unrot.permute(0, 2, 1, 3).reshape(bsz * seq_len, kv_heads * head_dim)
            v_flat = v_layer.permute(0, 2, 1, 3).reshape(bsz * seq_len, kv_heads * head_dim)
            flat_k[layer_i, idx : idx + bsz * seq_len] = k_flat.cpu()
            flat_v[layer_i, idx : idx + bsz * seq_len] = v_flat.cpu()

        idx += bsz * seq_len
        if (start // BATCH_SEQS) % 10 == 0:
            print(f"  processed {min(start + BATCH_SEQS, n_seqs)}/{n_seqs} sequences")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return flat_k, flat_v

def fit_ridge_topk(src_all: torch.Tensor, tgt_all: torch.Tensor, val_src: torch.Tensor, val_tgt: torch.Tensor, kind: str):
    """
    Memory-safe ridge regression using chunked GPU accumulation and CPU solve.
    Peak VRAM stays under ~1.5 GB regardless of N.
    """
    L_src, N, D = src_all.shape
    L_tgt = tgt_all.shape[0]
    CHUNK_SIZE = 16384
    weights = {}
    print(f"\nFitting {kind} ridge mapper ({L_src} -> {L_tgt}, top_k={TOP_K}, N={N:,} tokens)...")

    r2_scores = []
    for t_l in range(L_tgt):
        # 1. Layer selection on validation set (small, safe on GPU)
        yv = val_tgt[t_l].float().to(DEVICE)
        yv_c = yv - yv.mean(dim=0, keepdim=True)
        yv_norm = yv_c.norm() + 1e-8
        layer_corrs = []
        for s_l in range(L_src):
            xv = val_src[s_l].float().to(DEVICE)
            xv_c = xv - xv.mean(dim=0, keepdim=True)
            score = (xv_c * yv_c).sum().abs() / (xv_c.norm() * yv_norm + 1e-8)
            layer_corrs.append((score.item(), s_l))
            del xv, xv_c
        layer_corrs.sort(reverse=True)
        chosen = sorted([s_l for _, s_l in layer_corrs[:TOP_K]])
        feat_dim = TOP_K * D

        # 2. Compute means on CPU (zero VRAM used)
        y_mean = tgt_all[t_l].float().mean(dim=0, keepdim=True)
        x_mean = torch.cat([src_all[s_l].float().mean(dim=0, keepdim=True) for s_l in chosen], dim=1)

        y_mean_gpu = y_mean.to(DEVICE)
        x_mean_gpu = x_mean.to(DEVICE)

        # 3. Accumulate XtX and XtY in chunks on GPU
        XtX = torch.zeros((feat_dim, feat_dim), dtype=torch.float32, device=DEVICE)
        XtY = torch.zeros((feat_dim, D), dtype=torch.float32, device=DEVICE)

        for start in range(0, N, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, N)
            Xc = torch.cat([src_all[s_l, start:end].float() for s_l in chosen], dim=1).to(DEVICE)
            Xc.sub_(x_mean_gpu)
            Yc = tgt_all[t_l, start:end].float().to(DEVICE)
            Yc.sub_(y_mean_gpu)

            XtX.addmm_(Xc.T, Xc)
            XtY.addmm_(Xc.T, Yc)
            del Xc, Yc

        # 4. Solve on CPU (avoids cuBLAS Strsm error & frees GPU memory)
        XtX_cpu = XtX.cpu()
        XtY_cpu = XtY.cpu()
        del XtX, XtY, x_mean_gpu, y_mean_gpu

        XtX_cpu.diagonal().add_(RIDGE_ALPHA)
        W_cpu = torch.linalg.solve(XtX_cpu, XtY_cpu)
        del XtX_cpu, XtY_cpu

        # 5. Evaluate held-out R^2
        Xv = torch.cat([val_src[s_l].float() for s_l in chosen], dim=1).to(DEVICE)
        W_gpu = W_cpu.to(DEVICE)
        Y_pred = (Xv - x_mean.to(DEVICE)) @ W_gpu + y_mean.to(DEVICE)
        ss_res = ((yv - Y_pred) ** 2).sum().item()
        ss_tot = ((yv - yv.mean(dim=0, keepdim=True)) ** 2).sum().item()
        r2 = 1.0 - (ss_res / (ss_tot + 1e-8))
        r2_scores.append(r2)

        weights[f"{kind}.layer_{t_l}.W"] = W_cpu.to(torch.bfloat16)
        weights[f"{kind}.layer_{t_l}.x_mean"] = x_mean.to(torch.bfloat16)
        weights[f"{kind}.layer_{t_l}.y_mean"] = y_mean.to(torch.bfloat16)
        weights[f"{kind}.layer_{t_l}.chosen"] = torch.tensor(chosen, dtype=torch.int32)

        del Xv, W_gpu, Y_pred, yv, yv_c
        torch.cuda.empty_cache()

        if t_l % 6 == 0 or t_l == L_tgt - 1:
            print(f"  [{kind}] Target layer {t_l:2d}: chosen={chosen} | val R^2 = {r2:.4f}")

    print(f"  [{kind}] Mean held-out R^2 across {L_tgt} layers: {sum(r2_scores)/len(r2_scores):.4f}")
    return weights


def main():
    kv_cache_path = OUT_DIR / "extracted_kv.pt"

    if kv_cache_path.exists():
        print(f"Loading cached KV tensors from {kv_cache_path}...")
        data = torch.load(kv_cache_path, map_location="cpu", weights_only=True)
        src_k_cal, src_v_cal = data["src_k_cal"], data["src_v_cal"]
        src_k_val, src_v_val = data["src_k_val"], data["src_v_val"]
        tgt_k_cal, tgt_v_cal = data["tgt_k_cal"], data["tgt_v_cal"]
        tgt_k_val, tgt_v_val = data["tgt_k_val"], data["tgt_v_val"]
    else:
        cal_seqs = load_seqs(DATA_DIR / "calib_tokens.jsonl")
        val_seqs = load_seqs(DATA_DIR / "val_tokens.jsonl")
        print(f"Loaded {len(cal_seqs)} calib seqs, {len(val_seqs)} val seqs (seq_len={cal_seqs.shape[1]})")

        src_k_cal, src_v_cal = extract_unrotated_kv(SRC_MODEL, cal_seqs, "SRC-CAL")
        src_k_val, src_v_val = extract_unrotated_kv(SRC_MODEL, val_seqs, "SRC-VAL")

        tgt_k_cal, tgt_v_cal = extract_unrotated_kv(TGT_MODEL, cal_seqs, "TGT-CAL")
        tgt_k_val, tgt_v_val = extract_unrotated_kv(TGT_MODEL, val_seqs, "TGT-VAL")

        print(f"\nSaving extracted KV tensors to {kv_cache_path}...")
        torch.save({
            "src_k_cal": src_k_cal, "src_v_cal": src_v_cal,
            "src_k_val": src_k_val, "src_v_val": src_v_val,
            "tgt_k_cal": tgt_k_cal, "tgt_v_cal": tgt_v_cal,
            "tgt_k_val": tgt_k_val, "tgt_v_val": tgt_v_val,
        }, kv_cache_path)

    k_weights = fit_ridge_topk(src_k_cal, tgt_k_cal, src_k_val, tgt_k_val, kind="K")
    v_weights = fit_ridge_topk(src_v_cal, tgt_v_cal, src_v_val, tgt_v_val, kind="V")

    all_weights = {**k_weights, **v_weights}
    out_path = OUT_DIR / "qwen3_1.7b_to_4b_ridge.safetensors"
    all_weights = {k: v.contiguous() for k, v in {**k_weights, **v_weights}.items()}
    out_path = OUT_DIR / "qwen3_1.7b_to_4b_ridge.safetensors"
    save_file(all_weights, str(out_path))
    save_file(all_weights, str(out_path))
    print(f"\nSaved mapper weights to {out_path}")

if __name__ == "__main__":
    main()