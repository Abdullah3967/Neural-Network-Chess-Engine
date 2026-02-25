# selfplay_trainnn.py
import os
import time
import json
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import chess
import chess.engine

# ---------------------------
# Paths
# ---------------------------
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))

# ✅ Fixed directory name (no guessing)
SHARD_DIR = os.path.join(SRC_FOLDER, "selfplayshards")

MODEL_LATEST = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
ONNX_LATEST = os.path.join(SRC_FOLDER, "eval_latest.onnx")
CPPENGINE_ONNX_PATH = os.path.join(SRC_FOLDER, "cppengine", "eval.onnx")

STOCKFISH_PATH = os.path.join(SRC_FOLDER, "stockfish.exe")
LOG_FILE = os.path.join(SRC_FOLDER, "selfplay_training_log.json")


# ---------------------------
# Board -> Tensor
# ---------------------------
def board_to_tensor(board: chess.Board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            color_offset = 0 if piece.color == chess.WHITE else 6
            idx = pieces[piece.piece_type] + color_offset
            x[idx * 64 + square] = 1.0

    stm = 1.0 if board.turn == chess.WHITE else 0.0
    return x, stm


# ---------------------------
# Neural Network
# ---------------------------
class EvalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768 + 1, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x, stm):
        x = torch.cat([x, stm], dim=1)
        return self.net(x)


# ---------------------------
# Save Model + ONNX
# ---------------------------
def save_model(model):
    torch.save(model.state_dict(), MODEL_LATEST)

    dummy_x = torch.randn(1, 768)
    dummy_stm = torch.tensor([[1.0]])

    model.eval()
    torch.onnx.export(
        model,
        (dummy_x, dummy_stm),
        CPPENGINE_ONNX_PATH,
        input_names=["board", "stm"],
        output_names=["eval"],
        opset_version=16,
        dynamic_axes={
            "board": {0: "batch"},
            "stm": {0: "batch"},
            "eval": {0: "batch"},
        },
        do_constant_folding=True,
        export_params=True,
    )

    # Keep eval_latest.onnx in root too
    if os.path.exists(CPPENGINE_ONNX_PATH):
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
            do_constant_folding=True,
            export_params=True,
        )

    model.train()
    print("✅ Model + ONNX exported")


# ---------------------------
# Train From Selfplay Shards
# ---------------------------
def train_from_shards(model, device, epochs_per_shard=1, lr=1e-4, batch_size=256):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    if not os.path.isdir(SHARD_DIR):
        print("❌ selfplayshards directory not found:", SHARD_DIR)
        sys.exit(1)

    shards = sorted(f for f in os.listdir(SHARD_DIR) if f.endswith(".pt"))
    if not shards:
        print("❌ No .pt shards found in", SHARD_DIR)
        sys.exit(1)

    print(f"🔹 Found {len(shards)} shards")

    log_entries = []

    for shard in shards:
        path = os.path.join(SHARD_DIR, shard)
        print(f"\n--- Training on {shard} ---")

        data = torch.load(path, map_location="cpu")
        X, STM, Y = data["X"], data["STM"], data["Y"]

        dataset = torch.utils.data.TensorDataset(X, STM, Y)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

        for epoch in range(epochs_per_shard):
            total_loss = 0.0
            batches = 0

            for x, stm, y in loader:
                x = x.to(device)
                stm = stm.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                pred = model(x, stm)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batches += 1

            avg_loss = total_loss / batches
            print(f"Epoch {epoch+1} | Loss {avg_loss:.6f}")

        save_model(model)

        log_entries.append({
            "shard": shard,
            "loss": avg_loss,
            "timestamp": int(time.time())
        })

    return log_entries


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 🚫 Starting from scratch is NOT allowed
    if not os.path.exists(MODEL_LATEST):
        print("❌ eval_model_latest.pt not found.")
        print("You must have a base model before running selfplay training.")
        sys.exit(1)

    model = EvalNet().to(device)
    print("🔹 Loading existing model...")
    model.load_state_dict(torch.load(MODEL_LATEST, map_location=device))
    model.train()

    epochs_per_shard = 1
    lr = 1e-4
    batch_size = 256

    stats = train_from_shards(
        model,
        device,
        epochs_per_shard=epochs_per_shard,
        lr=lr,
        batch_size=batch_size
    )

    # Append to log
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            log = json.load(f)
    else:
        log = []

    log.append({
        "timestamp": int(time.time()),
        "training_stats": stats
    })

    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

    print("\n✅ Self-play training complete.")