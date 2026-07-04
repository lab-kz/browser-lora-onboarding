import sys, json, torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

repo, prompt = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(repo)
model = Qwen3_5ForConditionalGeneration.from_pretrained(repo, dtype=torch.float32)
model.eval()
enc = tok.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
ids = enc["input_ids"] if hasattr(enc, "__getitem__") and not torch.is_tensor(enc) else enc
with torch.no_grad():
    logits = model(ids).logits[0, -1]  # next-token logits at last position, text-only (no pixel_values)
out = {
    "repo": repo,
    "prompt": prompt,
    "input_ids": ids[0].tolist(),
    "logits": logits.float().tolist(),
}
print(json.dumps(out))
