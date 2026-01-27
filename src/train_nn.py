import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from board2 import Board
import chess.engine

# ---------------------------
# Helper: Convert Board -> 768 tensor
# ---------------------------
def board_to_tensor(board: Board):
    bitboards, side, _, _ = board.to_bitboards()
    x = np.zeros(768, dtype=np.float32)
    for piece in range(12):
        bb = bitboards[piece]
        for sq in range(64):
            if (bb >> sq) & 1:
                x[piece*64 + sq] = 1.0
    return x, float(1.0 if side == 0 else 0.0)  # side to move as float

# ---------------------------
# Simple MLP for evaluation
# ---------------------------
class EvalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, stm):
        # x: [batch_size, 768], stm: [batch_size, 1]
        x = x * torch.where(stm > 0.5, 1.0, -1.0)
        return self.net(x)


# ---------------------------
# Generate training data
# ---------------------------
def generate_data(boards, stockfish_path="stockfish.exe", depth=5):
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    X, y = [], []
    for b in boards:
        x, stm = board_to_tensor(b)
        # Create python-chess Board for Stockfish
        fen = b.to_fen()  # You need to implement Board.to_fen() in board2.py
        sf_board = chess.Board(fen)
        info = engine.analyse(sf_board, chess.engine.Limit(depth=depth))
        eval_cp = info["score"].white().score(mate_score=100000)
        if eval_cp is None:
            eval_cp = 0
        X.append(x)
        y.append(float(eval_cp))
    engine.quit()
    return torch.tensor(X), torch.tensor(y).unsqueeze(1)

# ---------------------------
# Training loop
# ---------------------------
def train_nn(X, y, epochs=50, lr=1e-3):
    model = EvalNet()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X, torch.ones(X.shape[0], 1))  # dummy stm
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss {loss.item():.2f}")
    return model

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    # ---------------------------
    # MOCK TEST (no Stockfish needed)
    # ---------------------------
    print("🔹 Generating mock data...")
    num_mock_positions = 10
    boards = [Board() for _ in range(num_mock_positions)]
    
    X, y = [], []
    for b in boards:
        x, stm = board_to_tensor(b)
        X.append(x)
        y.append(np.random.uniform(-100, 100))  # mock eval scores
    
    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)
    
    print("🔹 Training network on mock data...")
    model = train_nn(X, y, epochs=10, lr=1e-3)
    
    print("🔹 Exporting ONNX...")
    dummy_input = torch.randn(1, 768)
    dummy_stm   = torch.tensor([[1.0]])
    torch.onnx.export(
        model,
        (dummy_input, dummy_stm),
        "eval.onnx",
        input_names=["board", "stm"],
        output_names=["eval"],
        opset_version=16
    )
    print("✅ eval.onnx exported successfully")
