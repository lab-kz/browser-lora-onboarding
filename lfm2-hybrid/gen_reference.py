import sys, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, prompt = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32)
model.eval()
ids = tok.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    return_tensors="pt",
)
with torch.no_grad():
    logits = model(ids).logits[0, -1]  # next-token logits at last position
out = {
    "repo": repo,
    "prompt": prompt,
    "input_ids": ids[0].tolist(),
    "logits": logits.float().tolist(),
}
print(json.dumps(out))
