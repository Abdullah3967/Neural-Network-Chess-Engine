import chess.pgn
import chess.engine
import torch
import numpy as np
import os
import random

# ---------------------------
SRC = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR = os.path.join(SRC, "shards")

PGN_DIR = r"C:\Users\Moham\Downloads\Lichess Elite Database"
STOCKFISH = os.path.join(SRC, "stockfish.exe")

POSITIONS_PER_SHARD = 25000
SF_DEPTH = 8
SAMPLE_RATE = 0.15

os.makedirs(SHARD_DIR, exist_ok=True)

# ---------------------------
def board_to_tensor(board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {
        chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
        chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5
    }
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            idx = pieces[p.piece_type] + (0 if p.color else 6)
            x[idx * 64 + sq] = 1.0
    stm = 1.0 if board.turn == chess.WHITE else 0.0
    return x, stm

# ---------------------------
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)

X, STM, Y = [], [], []
shard_id = 0

for root, _, files in os.walk(PGN_DIR):
    for file in files:
        if not file.endswith(".pgn"):
            continue

        print(f"📖 Reading {file}")
        with open(os.path.join(root, file), encoding="utf-8", errors="ignore") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                board = game.board()
                for move in game.mainline_moves():
                    board.push(move)

                    if board.is_game_over():
                        continue
                    if random.random() > SAMPLE_RATE:
                        continue

                    x, stm = board_to_tensor(board)
                    info = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
                    score = info["score"].white().score(mate_score=100000)
                    if score is None:
                        score = 0

                    score = max(-1000, min(1000, score)) / 1000.0

                    X.append(x)
                    STM.append([stm])
                    Y.append([score])

                    if len(X) >= POSITIONS_PER_SHARD:
                        shard_path = os.path.join(SHARD_DIR, f"shard_{shard_id:04d}.pt")
                        torch.save({
                            "X": torch.tensor(X),
                            "STM": torch.tensor(STM),
                            "Y": torch.tensor(Y),
                        }, shard_path)

                        print(f"✅ Saved {shard_path}")
                        shard_id += 1
                        X, STM, Y = [], [], []

engine.quit()
print("🎉 PGN preprocessing complete")

