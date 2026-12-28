import json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "Qwen/Qwen3-1.7B"
SEQ_LEN = 1024
NUM_CAL_SEQS = 150      # ~153,600 calibration tokens
NUM_VAL_SEQS = 20       # ~20,480 held-out validation tokens

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

cal_seqs, val_seqs = [], []
buffer = []

for row in ds:
    tokens = tokenizer.encode(row["text"], add_special_tokens=False)
    buffer.extend(tokens + [tokenizer.eos_token_id])
    while len(buffer) >= SEQ_LEN:
        chunk = buffer[:SEQ_LEN]
        buffer = buffer[SEQ_LEN:]
        if len(cal_seqs) < NUM_CAL_SEQS:
            cal_seqs.append(chunk)
        elif len(val_seqs) < NUM_VAL_SEQS:
            val_seqs.append(chunk)
        else:
            break
    if len(val_seqs) >= NUM_VAL_SEQS:
        break

with open(OUT_DIR / "calib_tokens.jsonl", "w", encoding="utf-8") as f:
    for s in cal_seqs:
        f.write(json.dumps({"input_ids": s}) + "\n")

with open(OUT_DIR / "val_tokens.jsonl", "w", encoding="utf-8") as f:
    for s in val_seqs:
        f.write(json.dumps({"input_ids": s}) + "\n")

print(f"Saved {len(cal_seqs)} calibration seqs ({len(cal_seqs)*SEQ_LEN:,} tokens)")
print(f"Saved {len(val_seqs)} validation seqs ({len(val_seqs)*SEQ_LEN:,} tokens)")
