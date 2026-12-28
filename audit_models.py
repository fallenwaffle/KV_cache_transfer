from transformers import AutoConfig

MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
]

print(f"{'Model':<35} {'Layers':<8} {'KV Heads':<10} {'Head Dim':<10} {'Vocab':<10} {'RoPE Theta'}")
print("-" * 92)

for name in MODELS:
    try:
        cfg = AutoConfig.from_pretrained(name)
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        rope_theta = getattr(cfg, "rope_theta", "N/A")
        print(
            f"{name:<35} {cfg.num_hidden_layers:<8} "
            f"{cfg.num_key_value_heads:<10} {head_dim:<10} "
            f"{cfg.vocab_size:<10} {rope_theta}"
        )
    except Exception as e:
        print(f"{name:<35} ERROR: {e}")
