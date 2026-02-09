import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import chess
import chess.engine
import os
import time
import json


# ---------------------------
# Paths
# ---------------------------
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR = os.path.join(SRC_FOLDER, "shards")

MODEL_LATEST = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
ONNX_LATEST = os.path.join(SRC_FOLDER, "eval_latest.onnx")
STOCKFISH_PATH = os.path.join(SRC_FOLDER, "stockfish.exe")
LOG_FILE = os.path.join(SRC_FOLDER, "training_log.json")

# ---------------------------
# Helper: Convert python-chess Board -> tensor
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
        )

    def forward(self, x, stm):
        x = torch.cat([x, stm], dim=1)
        return self.net(x)

# ---------------------------
# Train from PT shards
# ---------------------------
def train_from_shards(model, shard_dir, epochs_per_shard=1, lr=1e-4):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    shards = sorted(f for f in os.listdir(shard_dir) if f.endswith(".pt"))
    print(f"🔹 Found {len(shards)} shards")

    for shard in shards:
        path = os.path.join(shard_dir, shard)
        data = torch.load(path)

        X, STM, Y = data["X"], data["STM"], data["Y"]
        dataset = torch.utils.data.TensorDataset(X, STM, Y)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=256, shuffle=True
        )

        for epoch in range(epochs_per_shard):
            total_loss = 0.0
            for x, stm, y in loader:
                optimizer.zero_grad()
                pred = model(x, stm)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            print(f"{shard} | Epoch {epoch+1} | Loss {avg_loss:.4f}")

        save_model(model)

# ---------------------------
# Compare NN vs Stockfish
# ---------------------------
def compare_net_vs_stockfish(model, board: chess.Board, depth=6):
    x, stm = board_to_tensor(board)
    x_t = torch.tensor([x], dtype=torch.float32)
    stm_t = torch.tensor([[stm]], dtype=torch.float32)

    with torch.no_grad():
        nn_eval = model(x_t, stm_t).item()

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    sf_eval = info["score"].white().score(mate_score=100000)
    engine.quit()

    error = abs(nn_eval * 1000 - sf_eval)
    print(
        f"Stockfish: {sf_eval} | NN: {nn_eval*1000:.0f} | Error: {error:.0f}"
    )
    return sf_eval, nn_eval, error

# ---------------------------
# Save model with backups + ONNX
# ---------------------------
def save_model(model, keep_backups=2):
    for i in reversed(range(1, keep_backups)):
        pt_old = os.path.join(SRC_FOLDER, f"eval_model_backup_{i}.pt")
        pt_new = os.path.join(SRC_FOLDER, f"eval_model_backup_{i+1}.pt")
        if os.path.exists(pt_old):
            os.replace(pt_old, pt_new)

        onnx_old = os.path.join(SRC_FOLDER, f"eval_backup_{i}.onnx")
        onnx_new = os.path.join(SRC_FOLDER, f"eval_backup_{i+1}.onnx")
        if os.path.exists(onnx_old):
            os.replace(onnx_old, onnx_new)

    if os.path.exists(MODEL_LATEST):
        os.replace(
            MODEL_LATEST,
            os.path.join(SRC_FOLDER, "eval_model_backup_1.pt"),
        )
    if os.path.exists(ONNX_LATEST):
        os.replace(
            ONNX_LATEST,
            os.path.join(SRC_FOLDER, "eval_backup_1.onnx"),
        )

    torch.save(model.state_dict(), MODEL_LATEST)

    dummy_x = torch.randn(1, 768)
    dummy_stm = torch.tensor([[1.0]])
    model.eval()
    torch.onnx.export(
    model,
    (dummy_x, dummy_stm),
    r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\eval.onnx",
    input_names=["board", "stm"],
    output_names=["eval"],
    opset_version=16,
    dynamic_axes={
        "board": {0: "batch"},
        "stm": {0: "batch"},
        "eval": {0: "batch"},
    },
    do_constant_folding=True,   # 🔹 Important: fold constants into the model
    export_params=True,          # 🔹 Embed all weights in the ONNX file
    keep_initializers_as_inputs=True
)

    
    model.train()
    print("✅ Saved model + ONNX")

# ---------------------------
# Log progress
# ---------------------------
def log_progress(sf_eval, nn_eval, error):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            log = json.load(f)
    else:
        log = []

    log.append(
        {
            "timestamp": int(time.time()),
            "stockfish_eval": sf_eval,
            "nn_eval": nn_eval * 1000,
            "error": error,
        }
    )

    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

    print(f"✅ Logged progress ({len(log)} entries)")

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    model = EvalNet()

    if os.path.exists(MODEL_LATEST):
        print("🔹 Loading existing model...")
        model.load_state_dict(torch.load(MODEL_LATEST))
    else:
        print("🔹 No existing model found. Starting fresh.")

    model.train()

    print("🔹 Training from shards...")
    train_from_shards(
        model,
        SHARD_DIR,
        epochs_per_shard=1,
        lr=1e-4,
    )

    # sanity check
    test_board = chess.Board()
    sf_eval, nn_eval, error = compare_net_vs_stockfish(model, test_board)
    log_progress(sf_eval, nn_eval, error)


