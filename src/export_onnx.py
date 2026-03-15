import torch
import os
import sys

SRC_FOLDER   = r"C:\Users\Moham\Downloads\Chess AI\src"
MODEL_LATEST = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
ONNX_PATH    = os.path.join(SRC_FOLDER, "cppengine", "eval.onnx")

print(f"Model path: {MODEL_LATEST}")
print(f"Model exists: {os.path.exists(MODEL_LATEST)}")
print(f"ONNX will save to: {ONNX_PATH}")

class EvalNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(769, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1)
        )
    def forward(self, x, stm):
        return self.net(torch.cat([x, stm], dim=1))

model = EvalNet()
print(f"Loading model...")
state = torch.load(MODEL_LATEST, map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()
print(f"Model loaded successfully")

dummy_x   = torch.randn(1, 768)
dummy_stm = torch.tensor([[1.0]])

print(f"Exporting ONNX...")
with torch.no_grad():
    torch.onnx.export(
        model,
        (dummy_x, dummy_stm),
        ONNX_PATH,
        input_names=["board", "stm"],
        output_names=["eval"],
        opset_version=17,
        dynamic_axes={
            "board": {0: "batch"},
            "stm":   {0: "batch"},
            "eval":  {0: "batch"},
        },
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        dynamo=False  # ← forces single file export
    )

size = os.path.getsize(ONNX_PATH)
print(f"ONNX exported: {ONNX_PATH}")
print(f"File size: {size:,} bytes")

if size < 100000:
    print("WARNING: File is too small — export may have failed!")
    sys.exit(1)
else:
    print("Export looks correct!")