import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import chess
import chess.engine
import random
import os
import time
import json

# ---------------------------
# Paths
# ---------------------------
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_LATEST = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
ONNX_LATEST = os.path.join(SRC_FOLDER, "eval_latest.onnx")
STOCKFISH_PATH = os.path.join(SRC_FOLDER, "stockfish.exe")
LOG_FILE = os.path.join(SRC_FOLDER, "training_log.json")

# ---------------------------
# Helper: Convert python-chess Board -> 768 tensor
# ---------------------------
def board_to_tensor(board: chess.Board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5
    }
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            color_offset = 0 if piece.color == chess.WHITE else 6
            piece_idx = pieces[piece.piece_type] + color_offset
            x[piece_idx * 64 + square] = 1.0
    stm = 1.0 if board.turn == chess.WHITE else 0.0
    return x, stm

# ---------------------------
# Random legal position generator
# ---------------------------
def random_legal_position(max_moves=30):
    board = chess.Board()
    for _ in range(random.randint(1, max_moves)):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            break
        board.push(random.choice(legal_moves))
    return board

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
            nn.Linear(64, 1)
        )

    def forward(self, x, stm):
        x = torch.cat([x, stm], dim=1)
        return self.net(x)

# ---------------------------
# Generate training data using Stockfish
# ---------------------------
def generate_dataset(num_positions=5, depth=2):
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    X, STM, Y = [], [], []

    for i in range(num_positions):
        board = random_legal_position()
        x, stm = board_to_tensor(board)
        sf_board = chess.Board(board.fen())

        info = engine.analyse(sf_board, chess.engine.Limit(depth=depth))
        eval_cp = info["score"].white().score(mate_score=100000)
        if eval_cp is None:
            eval_cp = 0

        eval_cp = np.clip(eval_cp, -1000, 1000) / 1000.0  # normalize
        X.append(x)
        STM.append([stm])
        Y.append([eval_cp])

        if i % 100 == 0:
            print(f"Generated {i}/{num_positions}")

    engine.quit()
    return (
        torch.tensor(np.array(X), dtype=torch.float32),
        torch.tensor(np.array(STM), dtype=torch.float32),
        torch.tensor(np.array(Y), dtype=torch.float32),
    )

# ---------------------------
# Training loop
# ---------------------------
def train_nn(model, X, STM, Y, epochs=20, lr=1e-3, batch_size=256):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    dataset = torch.utils.data.TensorDataset(X, STM, Y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        for x, stm, y in loader:
            optimizer.zero_grad()
            pred = model(x, stm)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss / len(loader):.4f}")
    return model

# ---------------------------
# Compare net vs Stockfish
# ---------------------------
def compare_net_vs_stockfish(model, test_board: chess.Board, depth=6):
    x, stm = board_to_tensor(test_board)
    x_t = torch.tensor([x], dtype=torch.float32)
    stm_t = torch.tensor([[stm]], dtype=torch.float32)
    with torch.no_grad():
        net_eval = model(x_t, stm_t).item()

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    info = engine.analyse(test_board, chess.engine.Limit(depth=depth))
    sf_eval = info["score"].white().score(mate_score=100000)
    engine.quit()

    error = abs(net_eval*1000 - sf_eval)
    print(f"Stockfish eval: {sf_eval}, NN eval: {net_eval*1000:.0f}, Error: {error:.0f}")
    return sf_eval, net_eval, error

# ---------------------------
# Save model safely with timestamp
# ---------------------------
def save_model(model, keep_backups=2):
    # Backup old models
    for i in reversed(range(1, keep_backups)):
        old_pt = os.path.join(SRC_FOLDER, f"eval_model_backup_{i}.pt")
        new_pt = os.path.join(SRC_FOLDER, f"eval_model_backup_{i+1}.pt")
        if os.path.exists(old_pt):
            os.replace(old_pt, new_pt)
            
        old_onnx = os.path.join(SRC_FOLDER, f"eval_backup_{i}.onnx")
        new_onnx = os.path.join(SRC_FOLDER, f"eval_backup_{i+1}.onnx")
        if os.path.exists(old_onnx):
            os.replace(old_onnx, new_onnx)

    # Backup latest → backup_1
    if os.path.exists(MODEL_LATEST):
        os.replace(MODEL_LATEST, os.path.join(SRC_FOLDER, "eval_model_backup_1.pt"))
    if os.path.exists(ONNX_LATEST):
        os.replace(ONNX_LATEST, os.path.join(SRC_FOLDER, "eval_backup_1.onnx"))

    # Save latest
    torch.save(model.state_dict(), MODEL_LATEST)
    dummy_x = torch.randn(1, 768)
    dummy_stm = torch.tensor([[1.0]])
    model.eval()
    torch.onnx.export(
        model,
        (dummy_x, dummy_stm),
        ONNX_LATEST,
        input_names=["board", "stm"],
        output_names=["eval"],
        opset_version=16
    )
    print(f"✅ Saved latest PyTorch and ONNX models (kept {keep_backups} backups)")

# ---------------------------
# Log training progress
# ---------------------------
def log_progress(sf_eval, nn_eval, error):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            log = json.load(f)
    else:
        log = []

    log.append({
        "timestamp": int(time.time()),
        "stockfish_eval": sf_eval,
        "nn_eval": nn_eval*1000,
        "error": error
    })

    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)
    print(f"✅ Logged training progress, total entries: {len(log)}")

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    model = EvalNet()
    if os.path.exists(MODEL_LATEST):
        print("🔹 Loading existing model...")
        model.load_state_dict(torch.load(MODEL_LATEST))
        model.train()
    else:
        print("🔹 No existing model found. Creating base model for first training run...")
        model.train()

    # Generate dataset & train
    print("🔹 Generating positions and training data...")
    X, STM, Y = generate_dataset(num_positions=5000, depth=6)
    model = train_nn(model, X, STM, Y, epochs=25)

    # Save safely
    save_model(model)

    # Test comparison & log
    test_board = random_legal_position()
    sf_eval, nn_eval, error = compare_net_vs_stockfish(model, test_board, depth=6)
    log_progress(sf_eval, nn_eval, error)

