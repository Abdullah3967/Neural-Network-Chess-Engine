# make_shards.py
import chess.pgn
import chess.engine
import torch
import numpy as np
import os
import random
import math

# ---------------------------
# Paths & config
# ---------------------------
SRC = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR = os.path.join(SRC, "shards")

PGN_DIR = r"C:\Users\Moham\Downloads\Lichess Elite Database"
STOCKFISH = os.path.join(SRC, "stockfish.exe")

POSITIONS_PER_SHARD = 25_000
SF_DEPTH = 8           # base depth
SF_DEPTH_DEEP = 16     # deeper depth for tactical/unstable positions
SAMPLE_RATE = 0.15

SWING_THRESHOLD_CP = 150  # cp difference that flags instability
MAX_MOVES_TO_CHECK = 12   # when scanning legal moves for instability

os.makedirs(SHARD_DIR, exist_ok=True)

# ---------------------------
# Resume logic
# ---------------------------
def get_starting_shard_id(shard_dir):
    existing = [
        int(f.split("_")[1].split(".")[0])
        for f in os.listdir(shard_dir)
        if f.startswith("shard_") and f.endswith(".pt")
    ]
    return max(existing) + 1 if existing else 0

# ---------------------------
# Board → NN input
# ---------------------------
def board_to_tensor(board: chess.Board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {
        chess.PAWN:   0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK:   3,
        chess.QUEEN:  4,
        chess.KING:   5,
    }

    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            idx = pieces[p.piece_type] + (0 if p.color else 6)
            x[idx * 64 + sq] = 1.0

    stm = 1.0 if board.turn == chess.WHITE else 0.0
    return x, stm

# ---------------------------
# Hanging detector
# ---------------------------
def is_high_value_hanging(board: chess.Board, piece_types=(chess.QUEEN,)):
    """
    True if a given piece type (queen by default) exists that is attacked by opponent and not defended.
    """
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type in piece_types:
            if board.is_attacked_by(not p.color, sq) and not board.is_attacked_by(p.color, sq):
                return True
    return False

# ---------------------------
# Stockfish engine
# ---------------------------
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)

X, STM, Y, FENS, Y_HANG = [], [], [], [], []
shard_id = get_starting_shard_id(SHARD_DIR)
print(f"🔁 Resuming from shard_{shard_id:04d}.pt")

# ---------------------------
# PGN processing
# ---------------------------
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

                    # get base SF eval
                    info = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
                    score = info["score"].white().score(mate_score=100000)
                    if score is None:
                        score = 0

                    # detect instability: check a subset of legal moves (captures + up to MAX)
                    unstable = False
                    legal_moves = list(board.legal_moves)
                    moves_to_check = []
                    # prioritize captures/attacks
                    captures = [m for m in legal_moves if board.is_capture(m)]
                    moves_to_check.extend(captures[:MAX_MOVES_TO_CHECK])
                    if len(moves_to_check) < MAX_MOVES_TO_CHECK:
                        # fill with non-capture moves (random sample)
                        others = [m for m in legal_moves if m not in moves_to_check]
                        random.shuffle(others)
                        moves_to_check.extend(others[: max(0, MAX_MOVES_TO_CHECK - len(moves_to_check))])

                    base_cp = score if score is not None else 0
                    for mv in moves_to_check:
                        nb = board.copy()
                        nb.push(mv)
                        info2 = engine.analyse(nb, chess.engine.Limit(depth=SF_DEPTH))
                        s2 = info2["score"].white().score(mate_score=100000)
                        if s2 is None:
                            s2 = 0
                        # compute swing from base (from same white-perspective)
                        if abs(s2 - base_cp) >= SWING_THRESHOLD_CP:
                            unstable = True
                            break

                    # if unstable, get deeper evaluation
                    if unstable:
                        info_deep = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH_DEEP))
                        score = info_deep["score"].white().score(mate_score=100000)
                        if score is None:
                            score = 0

                    # clamp & normalize
                    score = max(-1000, min(1000, score)) / 1000.0

                    x, stm = board_to_tensor(board)
                    fen = board.fen()
                    hang = 1.0 if is_high_value_hanging(board) else 0.0

                    X.append(x)
                    STM.append([stm])
                    Y.append([score])
                    FENS.append(fen)
                    Y_HANG.append([hang])

                    # ---------------------------
                    # Save full shard
                    # ---------------------------
                    if len(X) >= POSITIONS_PER_SHARD:
                        shard_path = os.path.join(SHARD_DIR, f"shard_{shard_id:04d}.pt")

                        torch.save({
                            "X": torch.from_numpy(np.array(X, dtype=np.float32)),
                            "STM": torch.from_numpy(np.array(STM, dtype=np.float32)),
                            "Y": torch.from_numpy(np.array(Y, dtype=np.float32)),
                            "FENs": FENS,
                            "Y_hang": torch.from_numpy(np.array(Y_HANG, dtype=np.float32))
                        }, shard_path)

                        print(f"✅ Saved {shard_path} (unstable={unstable})")

                        shard_id += 1
                        X.clear()
                        STM.clear()
                        Y.clear()
                        FENS.clear()
                        Y_HANG.clear()

# ---------------------------
# Save final partial shard
# ---------------------------
if len(X) > 0:
    shard_path = os.path.join(SHARD_DIR, f"shard_{shard_id:04d}.pt")
    torch.save({
        "X": torch.from_numpy(np.array(X, dtype=np.float32)),
        "STM": torch.from_numpy(np.array(STM, dtype=np.float32)),
        "Y": torch.from_numpy(np.array(Y, dtype=np.float32)),
        "FENs": FENS,
        "Y_hang": torch.from_numpy(np.array(Y_HANG, dtype=np.float32))
    }, shard_path)
    print(f"✅ Saved final partial shard {shard_path}")

engine.quit()
print("PGN preprocessing complete")
