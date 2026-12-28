import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import gc
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from safetensors.torch import load_file

SRC_MODEL = "Qwen/Qwen3-1.7B"
TGT_MODEL = "Qwen/Qwen3-4B"
MAPPER_PATH = Path("cache/qwen3_1.7b_to_4b_ridge.safetensors")

DEVICE = "cuda"
DTYPE = torch.bfloat16
CONTEXT_LENGTHS = [2048, 4096, 8192]

FACTS = {
    "Q3_REV": "$14.82M",
    "CHURN": "3.4%",
    "TOP_REGION": "APAC-South",
    "SQL_TICKET": "INC-94821",
}

REPORT_PROMPT = (
    "\n\nBased strictly on the SQL logs and RAG notes above, write a concise 4-bullet "
    "executive summary citing Q3 revenue, churn rate, top region, and the incident ticket ID."
)

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (k * cos) + (rotate_half(k) * sin)

def apply_rope_inverse(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (k * cos) - (rotate_half(k) * sin)

def build_context(tokenizer, target_tokens: int) -> torch.Tensor:
    core = (
        f"[SQL QUERY RESULT] SELECT region, revenue, churn FROM quarterly_metrics WHERE quarter='Q3'; "
        f"-> top_region={FACTS['TOP_REGION']}, q3_revenue={FACTS['Q3_REV']}, churn_rate={FACTS['CHURN']}.\n"
        f"[INCIDENT LOG] Ticket {FACTS['SQL_TICKET']} resolved latency spike on shard-4 in {FACTS['TOP_REGION']}.\n"
    )
    filler = (
        "[RAG NOTE] Standard enterprise telemetry confirms nominal throughput across regional ingestion pipelines. "
        "Database replicas remained synchronized within acceptable SLA bounds during weekly maintenance windows.\n"
    )
    core_ids = tokenizer.encode(core, add_special_tokens=False)
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    repeats = max(0, (target_tokens - len(core_ids)) // len(filler_ids) + 1)
    # Place the key facts around 40% into the context
    prefix_reps = int(repeats * 0.4)
    suffix_reps = repeats - prefix_reps
    ids = (filler_ids * prefix_reps) + core_ids + (filler_ids * suffix_reps)
    return torch.tensor([ids[:target_tokens]], dtype=torch.long, device=DEVICE)

def load_mapper(path: Path):
    print(f"Loading ridge mapper from {path}...")
    raw = load_file(str(path), device=DEVICE)
    num_tgt_layers = 0
    while f"K.layer_{num_tgt_layers}.W" in raw:
        num_tgt_layers += 1

    mapper = {"K": [], "V": [], "num_tgt_layers": num_tgt_layers}
    for kind in ("K", "V"):
        for l in range(num_tgt_layers):
            mapper[kind].append({
                "W": raw[f"{kind}.layer_{l}.W"].to(DTYPE),
                "x_mean": raw[f"{kind}.layer_{l}.x_mean"].to(DTYPE),
                "y_mean": raw[f"{kind}.layer_{l}.y_mean"].to(DTYPE),
                "chosen": raw[f"{kind}.layer_{l}.chosen"].cpu().tolist(),
            })
    return mapper

@torch.no_grad()
def map_kv_cache(
    src_cache: DynamicCache,
    src_rotary_emb,
    tgt_rotary_emb,
    mapper: dict,
    seq_len: int,
    tgt_kv_heads: int,
    tgt_head_dim: int,
) -> DynamicCache:
    pos_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    dummy = torch.empty((1, seq_len, tgt_head_dim), dtype=DTYPE, device=DEVICE)
    src_cos, src_sin = src_rotary_emb(dummy, pos_ids)
    tgt_cos, tgt_sin = tgt_rotary_emb(dummy, pos_ids)

    # Extract and un-rotate all source layers once
    src_k_flat = []
    src_v_flat = []
    num_src_layers = len(src_cache.layers)
    for i in range(num_src_layers):
        k_l = src_cache.layers[i].keys
        v_l = src_cache.layers[i].values
        k_unrot = apply_rope_inverse(k_l, src_cos, src_sin)
        src_k_flat.append(k_unrot.permute(0, 2, 1, 3).reshape(seq_len, tgt_kv_heads * tgt_head_dim))
        src_v_flat.append(v_l.permute(0, 2, 1, 3).reshape(seq_len, tgt_kv_heads * tgt_head_dim))

    tgt_cache = DynamicCache()
    for t_l in range(mapper["num_tgt_layers"]):
        # Map Keys
        km = mapper["K"][t_l]
        Xk = torch.cat([src_k_flat[s] for s in km["chosen"]], dim=1)
        Yk = (Xk - km["x_mean"]) @ km["W"] + km["y_mean"]
        k_4d = Yk.view(1, seq_len, tgt_kv_heads, tgt_head_dim).permute(0, 2, 1, 3)
        k_rot = apply_rope(k_4d, tgt_cos, tgt_sin)

        # Map Values
        vm = mapper["V"][t_l]
        Xv = torch.cat([src_v_flat[s] for s in vm["chosen"]], dim=1)
        Yv = (Xv - vm["x_mean"]) @ vm["W"] + vm["y_mean"]
        v_4d = Yv.view(1, seq_len, tgt_kv_heads, tgt_head_dim).permute(0, 2, 1, 3)

        tgt_cache.update(k_rot, v_4d, t_l)

    return tgt_cache

@torch.no_grad()
def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()

@torch.no_grad()
def main():
    tokenizer = AutoTokenizer.from_pretrained(TGT_MODEL)
    mapper = load_mapper(MAPPER_PATH)

    print(f"Loading {SRC_MODEL} and {TGT_MODEL} in {DTYPE}...")
    src_model = AutoModelForCausalLM.from_pretrained(SRC_MODEL, dtype=DTYPE, device_map=DEVICE, use_kernels=False).eval()
    tgt_model = AutoModelForCausalLM.from_pretrained(TGT_MODEL, dtype=DTYPE, device_map=DEVICE, use_kernels=False).eval()

    prompt_ids = tokenizer.encode(REPORT_PROMPT, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    kv_heads = tgt_model.config.num_key_value_heads
    head_dim = getattr(tgt_model.config, "head_dim", tgt_model.config.hidden_size // tgt_model.config.num_attention_heads)

    print("\n" + "=" * 92)
    print(f"{'Ctx Len':<10} {'Native 4B (ms)':<16} {'Warm Handoff (ms)':<19} {'Speedup (Warm)':<16} {'Cold Handoff (ms)':<19} {'Map Only (ms)'}")
    print("=" * 92)

    for ctx_len in CONTEXT_LENGTHS:
        ctx_ids = build_context(tokenizer, ctx_len)
        full_ids = torch.cat([ctx_ids, prompt_ids], dim=1)

        # Warmup pass for first length
        if ctx_len == CONTEXT_LENGTHS[0]:
            _ = src_model(input_ids=ctx_ids[:, :128], use_cache=True)
            _ = tgt_model(input_ids=ctx_ids[:, :128], use_cache=True)
            torch.cuda.synchronize()

        # 1. Native 4B Cold Prefill TTFT
        try:
            t0 = sync_time()
            out_nat = tgt_model(input_ids=full_ids, use_cache=True)
            _ = out_nat.logits[:, -1, :].argmax(dim=-1)
            t_native = (sync_time() - t0) * 1000
            del out_nat
        except torch.OutOfMemoryError:
            t_native = float("nan")
        torch.cuda.empty_cache()


        # 2. Source 1.7B Prefill
        t0 = sync_time()
        src_out = src_model(input_ids=ctx_ids, use_cache=True)
        src_cache = src_out.past_key_values
        t_src = (sync_time() - t0) * 1000

        # 3. Map KV Cache + Target Prompt Prefill (Warm Handoff)
        t0 = sync_time()
        tgt_cache = map_kv_cache(
            src_cache, src_model.model.rotary_emb, tgt_model.model.rotary_emb,
            mapper, ctx_len, kv_heads, head_dim
        )
        t_map = (sync_time() - t0) * 1000

        # Hybrid handoff: target natively prefills the final report prompt on top of mapped cache
        t1 = sync_time()
        pos_prompt = torch.arange(ctx_len, ctx_len + prompt_ids.shape[1], device=DEVICE).unsqueeze(0)
        out_hyb = tgt_model(
            input_ids=prompt_ids,
            past_key_values=tgt_cache,
            position_ids=pos_prompt,
            use_cache=True,
        )
        _ = out_hyb.logits[:, -1, :].argmax(dim=-1)
        t_prompt = (sync_time() - t1) * 1000

        t_warm = t_map + t_prompt
        t_cold = t_src + t_warm
        speedup_warm = t_native / t_warm if t_warm > 0 else 0.0

        print(
            f"{ctx_len:<10} {t_native:<16.1f} {t_warm:<19.1f} {speedup_warm:<16.2f}x {t_cold:<19.1f} {t_map:.1f}"
        )

        # Quick factual retention test on 4096 tokens
        if ctx_len == 4096:
            gen_tokens = []
            next_token = out_hyb.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past = out_hyb.past_key_values
            cur_pos = ctx_len + prompt_ids.shape[1]

            for _ in range(160):
                gen_tokens.append(next_token.item())
                if next_token.item() == tokenizer.eos_token_id:
                    break
                pos_t = torch.tensor([[cur_pos]], device=DEVICE)
                step_out = tgt_model(
                    input_ids=next_token,
                    past_key_values=past,
                    position_ids=pos_t,
                    use_cache=True,
                )
                next_token = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                past = step_out.past_key_values
                cur_pos += 1
                
            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            print("\n--- 4k Hybrid Handoff Generated Report ---")
            print(gen_text)
            hits = [k for k, v in FACTS.items() if v in gen_text]
            print(f"Factual retention: {len(hits)}/{len(FACTS)} -> {hits}")
            print("-" * 42 + "\n")

        del src_out, src_cache, tgt_cache, out_hyb
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
