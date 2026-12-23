import os
import sys
import torch
from tokenizers import Tokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
eos_id = tokenizer.token_to_id("<|endoftext|>")

ckpt = torch.load("checkpoints/sft_model.pt", map_location=device, weights_only=False)
model = FrontierSLM(ckpt["config"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

print("FrontierSLM Chat Ready! Type 'quit' to exit.\n")

while True:
    user_msg = input("You > ").strip()
    if user_msg.lower() in {"quit", "exit"}:
        break
    if not user_msg:
        continue

    prompt = f"<|user|>{user_msg}<|assistant|>"
    ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)

    out = model.generate(ids, max_new_tokens=150, temperature=0.7, top_k=40)
    new_tokens = out[0][ids.size(1):].tolist()
    if eos_id in new_tokens:
        new_tokens = new_tokens[: new_tokens.index(eos_id)]

    print(f"SLM > {tokenizer.decode(new_tokens).strip()}\n")