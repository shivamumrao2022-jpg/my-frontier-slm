import os
import sys
import torch
import netron

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.transformer import FrontierSLM

ckpt = torch.load("checkpoints/sft_model.pt", map_location="cpu", weights_only=False)
model = FrontierSLM(ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()

# Export a dummy forward pass to ONNX
dummy_input = torch.randint(0, ckpt["config"].vocab_size, (1, 16))
torch.onnx.export(
    model,
    (dummy_input,),
    "checkpoints/frontier_slm.onnx",
    input_names=["token_ids"],
    output_names=["logits"],
    opset_version=17,
)

print("Opening interactive neural network graph in your browser...")
netron.start("checkpoints/frontier_slm.onnx")