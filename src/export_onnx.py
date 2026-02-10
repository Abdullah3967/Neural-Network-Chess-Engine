import torch
import os

# Paths
SRC_FOLDER = os.path.dirname(__file__)
MODEL_LATEST = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
ONNX_LATEST  = os.path.join(SRC_FOLDER, "cppengine", "eval.onnx")

# Dummy input
dummy_x = torch.randn(1, 768)
dummy_stm = torch.tensor([[1.0]])

# Load PyTorch model definition
class EvalNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(768 + 1, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1)
        )

    def forward(self, x, stm):
        x = torch.cat([x, stm], dim=1)
        return self.net(x)

# Load model state
model = EvalNet()
state = torch.load(MODEL_LATEST, map_location="cpu")
model.load_state_dict(state)
model.eval()

# Export to ONNX (single file, no external data)
torch.onnx.export(
    model,
    (dummy_x, dummy_stm),
    ONNX_LATEST,
    input_names=["board", "stm"],
    output_names=["eval"],
    opset_version=16,
    dynamic_axes={
        "board": {0: "batch"},
        "stm": {0: "batch"},
        "eval": {0: "batch"},
    },
    export_params=True,
    do_constant_folding=True,
    keep_initializers_as_inputs=False   
)


print("✅ ONNX model exported to single file:", ONNX_LATEST)


