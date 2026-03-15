# make_shards.py — your machine (9 engines, depth 8)
import chess.pgn
import chess.engine
import torch
import numpy as np
import os
import random
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

#I use this script to generate data for my nn. I read a lot of pgn games from lichess elite database extract
#useful chess poistions ask stockfish to evaluate them and save that data in chunks called shards to train nn

# ── Config ────────────────────────────────────────────────────────────────────
SRC           = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR     = os.path.join(SRC, "shards")
PGN_DIR       = r"C:\Users\Moham\Downloads\Lichess Elite Database"
STOCKFISH     = os.path.join(SRC, "stockfish.exe")
PROGRESS_FILE = os.path.join(SRC, "shard_progress.json")

NUM_ENGINES         = 9
POSITIONS_PER_SHARD = 25_000
SF_DEPTH            = 8
SAMPLE_RATE         = 0.08
MIN_PIECES          = 5        # skip <= 5 pieces (TB territory)
MIN_MOVE            = 8        # skip first 8 moves (opening)
MAX_SCORE_CP        = 800      # skip lopsided positions not very useful for training

os.makedirs(SHARD_DIR, exist_ok=True) # shard saved batch of training data

# ── Progress tracking ─────────────────────────────────────────────────────────
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"last_file": None, "last_game_idx": 0}

def save_progress(last_file, last_game_idx):
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"last_file": last_file, "last_game_idx": last_game_idx}, f)

# ── Shard resume ──────────────────────────────────────────────────────────────
def get_starting_shard_id(shard_dir):
    existing = [
        int(f.split("_")[1].split(".")[0])
        for f in os.listdir(shard_dir)
        if f.startswith("shard_") and f.endswith(".pt")
    ]
    return max(existing) + 1 if existing else 0

# ── Board → tensor ────────────────────────────────────────────────────────────
def board_to_tensor(board):
    x = np.zeros(768, dtype=np.float32) # board representation for neural net
    #6 piece types 2 colours 64 squares 6 *2*64=768 kept it small as possible for speed
    pieces = {chess.PAWN:0, chess.KNIGHT:1, chess.BISHOP:2,
              chess.ROOK:3, chess.QUEEN:4, chess.KING:5}
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            idx = pieces[p.piece_type] + (0 if p.color else 6)
            x[idx * 64 + sq] = 1.0
    stm = 1.0 if board.turn == chess.WHITE else 0.0 #side to move
    return x, stm

def is_high_value_hanging(board):
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.QUEEN:
            if (board.is_attacked_by(not p.color, sq) and
                not board.is_attacked_by(p.color, sq)):
                return True
    return False # this is so engine doesnt blunder queen which it was doing early

# ── Engine pool ───────────────────────────────────────────────────────────────
print(f"Starting {NUM_ENGINES} Stockfish engines...")
engine_queue = Queue()
engines = []
for _ in range(NUM_ENGINES):
    e = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    e.configure({"Threads": 1, "Hash": 16})
    engines.append(e)
    engine_queue.put(e)
print(f"{NUM_ENGINES} engines ready.")

def analyse_fen(fen): # this is for stockfish to analyse fen
    board = chess.Board(fen)
    eng = engine_queue.get()
    try:
        info = eng.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
        score = info["score"].white().score(mate_score=100000) or 0
        return fen, score
    finally:
        engine_queue.put(eng)

# ── State ─────────────────────────────────────────────────────────────────────
shard_id      = get_starting_shard_id(SHARD_DIR)
progress      = load_progress()
X, STM, Y, FENS, Y_HANG = [], [], [], [], []
pending_fens  = []
pending_meta  = {}
BATCH_SIZE    = NUM_ENGINES * 8

print(f"Resuming from shard_{shard_id:04d}.pt")
print(f"Last file: {progress['last_file']}, last game: {progress['last_game_idx']}")

def save_shard():
    global shard_id
    shard_path = os.path.join(SHARD_DIR, f"shard_{shard_id:04d}.pt")
    torch.save({
        "X":      torch.from_numpy(np.array(X,      dtype=np.float32)),
        "STM":    torch.from_numpy(np.array(STM,    dtype=np.float32)),
        "Y":      torch.from_numpy(np.array(Y,      dtype=np.float32)),
        "FENs":   FENS[:],
        "Y_hang": torch.from_numpy(np.array(Y_HANG, dtype=np.float32))
    }, shard_path)
    print(f"Saved shard_{shard_id:04d}.pt  ({len(X)} positions)")
    shard_id += 1
    X.clear(); STM.clear(); Y.clear(); FENS.clear(); Y_HANG.clear()

def flush_batch(): # analyse pending fens in parralel
    if not pending_fens:
        return
    with ThreadPoolExecutor(max_workers=NUM_ENGINES) as ex:
        futures = {ex.submit(analyse_fen, fen): fen for fen in pending_fens}
        for future in as_completed(futures):
            try:
                fen, score = future.result()
                if abs(score) > MAX_SCORE_CP:
                    continue
                score_norm = max(-1000, min(1000, score)) / 1000.0 #eval roughly between[-1,1] raw large values can make optimisation harder
                x, stm, hang = pending_meta[fen]
                X.append(x); STM.append([stm])
                Y.append([score_norm]); FENS.append(fen)
                Y_HANG.append([hang])
            except Exception as e:
                print(f"Analysis error: {e}")
    pending_fens.clear()
    pending_meta.clear()
    if len(X) >= POSITIONS_PER_SHARD:
        save_shard()

# ── PGN files ─────────────────────────────────────────────────────────────────
pgn_files = sorted([f for f in os.listdir(PGN_DIR) if f.endswith(".pgn")])

if progress["last_file"] and progress["last_file"] in pgn_files:
    start_idx = pgn_files.index(progress["last_file"])
else:
    start_idx = 0

try:
    for file_idx, fname in enumerate(pgn_files[start_idx:], start=start_idx):
        fpath = os.path.join(PGN_DIR, fname)
        print(f"Reading {fname}  ({file_idx+1}/{len(pgn_files)})")

        game_idx    = 0
        resume_game = progress["last_game_idx"] if fname == progress["last_file"] else 0

        with open(fpath, encoding="utf-8", errors="ignore") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                game_idx += 1
                if game_idx <= resume_game:
                    continue

                board = game.board()
                for move in game.mainline_moves():
                    board.push(move)

                    # ── Filters ──────────────────────────────────────────
                    if board.is_game_over():                 continue
                    if board.fullmove_number < MIN_MOVE:     continue
                    if len(board.piece_map()) <= MIN_PIECES: continue
                    if random.random() > SAMPLE_RATE:        continue #we dont need to ana;yse these
                    # we sample so dataset is not too large and positions not too simmilar

                    fen    = board.fen()
                    x, stm = board_to_tensor(board)
                    hang   = 1.0 if is_high_value_hanging(board) else 0.0

                    pending_fens.append(fen)
                    pending_meta[fen] = (x, stm, hang)

                    if len(pending_fens) >= BATCH_SIZE:
                        flush_batch()
                        save_progress(fname, game_idx)

        save_progress(fname, 0)
        print(f"Done {fname} — shards so far: {shard_id}")

    # Final flush
    flush_batch()
    if X:
        save_shard()

finally:
    for e in engines:
        try:
            e.quit()
        except:
            pass
    print("Done.")