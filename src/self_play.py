# self_play.py
import chess
import chess.engine
import chess.pgn
import torch
import torch.nn as nn
import numpy as np
import os
import sys
import random
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# ── Paths ─────────────────────────────────────────────────────────────────────
SRC           = os.path.dirname(os.path.abspath(__file__))
STOCKFISH     = os.path.join(SRC, "stockfish.exe")
SHARD_DIR     = os.path.join(SRC, "shards", "self_play")
MODEL_LATEST  = os.path.join(SRC, "eval_model_latest.pt")
ONNX_PATH     = os.path.join(SRC, "cppengine", "eval.onnx")
PROGRESS_FILE = os.path.join(SRC, "self_play_progress.json")
ILLEGAL_LOG   = os.path.join(SRC, "self_play_illegal_moves.jsonl")

# ── Init engine ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(SRC, "cppengine"))
os.environ['PATH'] = os.path.join(SRC, "cppengine") + os.pathsep + os.environ['PATH']
import cpp_engine

# Book for diverse openings
cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\M11.2.bin")
print("Opening book loaded")

# TB for correct endgame play and shorter games
cpp_engine.init_tb(r"C:\Users\Moham\Downloads\syzygy345")
print(f"TB largest: {cpp_engine.tb_largest()} pieces")

os.makedirs(SHARD_DIR, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
NUM_GAMES           = 500
DEPTH               = 5
SF_DEPTH            = 12
MAX_MOVES           = 120
MIN_PIECES          = 6
MIN_MOVE            = 8
MAX_SCORE_CP        = 800
BLUNDER_THRESHOLD   = 150   # cp drop that counts as blunder
ERROR_THRESHOLD     = 0.10  # skip if NN already agrees with SF within 10%
POSITIONS_PER_SHARD = 2000
NUM_SF_ENGINES      = 4     # parallel SF for labelling

# ── Neural Network ─────────────────────────────────────────────────────────────
class EvalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(769, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, stm):
        return self.net(torch.cat([x, stm], dim=1))

# Load current network for error-based sampling
current_model = EvalNet()
if os.path.exists(MODEL_LATEST):
    current_model.load_state_dict(
        torch.load(MODEL_LATEST, weights_only=True))
current_model.eval()
print(f"Loaded model from {MODEL_LATEST}")

def get_nn_eval(board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {chess.PAWN:0, chess.KNIGHT:1, chess.BISHOP:2,
              chess.ROOK:3, chess.QUEEN:4, chess.KING:5}
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            idx = pieces[p.piece_type] + (0 if p.color else 6)
            x[idx * 64 + sq] = 1.0
    stm = 1.0 if board.turn == chess.WHITE else 0.0
    x_t   = torch.from_numpy(x).unsqueeze(0)                  
    stm_t = torch.tensor([[stm]], dtype=torch.float32)
    with torch.no_grad():
        return current_model(x_t, stm_t).item()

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

def log_illegal_event(payload):
    try:
        with open(ILLEGAL_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception as e:
        print(f"Could not write illegal move log: {e}")

# ── Engine move ────────────────────────────────────────────────────────────────
def get_engine_move(board, depth=DEPTH, hash_history=None):
    bbs = [0] * 12
    pm  = {
        (chess.PAWN,   True):0, (chess.KNIGHT, True):1,
        (chess.BISHOP, True):2, (chess.ROOK,   True):3,
        (chess.QUEEN,  True):4, (chess.KING,   True):5,
        (chess.PAWN,  False):6, (chess.KNIGHT,False):7,
        (chess.BISHOP,False):8, (chess.ROOK,  False):9,
        (chess.QUEEN, False):10,(chess.KING,  False):11,
    }
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            bbs[pm[(p.piece_type, p.color)]] |= (1 << sq)

    side     = 0 if board.turn == chess.WHITE else 1
    castling = 0
    if board.has_kingside_castling_rights(chess.WHITE):  castling |= 1
    if board.has_queenside_castling_rights(chess.WHITE): castling |= 2
    if board.has_kingside_castling_rights(chess.BLACK):  castling |= 4
    if board.has_queenside_castling_rights(chess.BLACK): castling |= 8

    ep_file = -1
    if board.ep_square is not None:
        ep_file = chess.square_file(board.ep_square)

    cb = cpp_engine.Board()
    cb.from_python(bbs, side, castling, ep_file)

    # Pass hash history for repetition detection
    cb.clear_game_history()
    if hash_history:
        for h in hash_history:
            cb.push_position_hash(h)

    result = cb.search_nn(depth)
    if result is None:
        return None, {"reason": "engine_returned_none", "fen": board.fen()}

    init_r, init_c, fin_r, fin_c = result
    from_sq = (7 - init_r) * 8 + init_c
    to_sq   = (7 - fin_r)  * 8 + fin_c
    move    = chess.Move(from_sq, to_sq)

    p = board.piece_at(from_sq)
    if p and p.piece_type == chess.PAWN:
        if (board.turn == chess.WHITE and chess.square_rank(to_sq) == 7) or \
           (board.turn == chess.BLACK and chess.square_rank(to_sq) == 0):
            move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)

    if move not in board.legal_moves:
        return None, {
            "reason": "illegal_move",
            "fen": board.fen(),
            "uci": move.uci(),
            "from_sq": from_sq,
            "to_sq": to_sq,
            "piece": str(board.piece_at(from_sq)) if board.piece_at(from_sq) else None,
            "side_to_move": "white" if board.turn == chess.WHITE else "black",
            "depth": depth
        }

    return move, None


def play_game(depth=DEPTH):
    board = chess.Board()
    position_counts = {}
    fens = []
    hash_history = []

    while not board.is_game_over():
        if board.fullmove_number > MAX_MOVES:
            return fens, "max_moves", "draw"
        if len(board.piece_map()) <= MIN_PIECES:
            return fens, "endgame_cutoff", "draw"

        # Python-side threefold detection
        key = ' '.join(board.fen().split(' ')[:4])
        position_counts[key] = position_counts.get(key, 0) + 1
        if position_counts[key] >= 3:
            return fens, "threefold", "draw"

        # Compute C++ hash for current position and add to history
        bbs = [0] * 12
        pm  = {
            (chess.PAWN,   True):0, (chess.KNIGHT, True):1,
            (chess.BISHOP, True):2, (chess.ROOK,   True):3,
            (chess.QUEEN,  True):4, (chess.KING,   True):5,
            (chess.PAWN,  False):6, (chess.KNIGHT,False):7,
            (chess.BISHOP,False):8, (chess.ROOK,  False):9,
            (chess.QUEEN, False):10,(chess.KING,  False):11,
        }
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p:
                bbs[pm[(p.piece_type, p.color)]] |= (1 << sq)

        side     = 0 if board.turn == chess.WHITE else 1
        castling = 0
        if board.has_kingside_castling_rights(chess.WHITE):  castling |= 1
        if board.has_queenside_castling_rights(chess.WHITE): castling |= 2
        if board.has_kingside_castling_rights(chess.BLACK):  castling |= 4
        if board.has_queenside_castling_rights(chess.BLACK): castling |= 8
        ep_file = -1
        if board.ep_square is not None:
            ep_file = chess.square_file(board.ep_square)

        tmp = cpp_engine.Board()
        tmp.from_python(bbs, side, castling, ep_file)
        current_hash = tmp.get_current_hash()
        hash_history.append(current_hash)

        move, err = get_engine_move(board, depth, hash_history)
        if err is not None:
            return [], err, "invalid"

        if board.fullmove_number >= MIN_MOVE:
            fens.append(board.fen())

        board.push(move)

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return fens, "ok", "draw"
    if outcome.winner == chess.WHITE:
        return fens, "ok", "white_wins"
    return fens, "ok", "black_wins"

# ── SF labelling pool ──────────────────────────────────────────────────────────
print(f"Starting {NUM_SF_ENGINES} Stockfish engines...")
sf_queue = Queue()
sf_engines = []
for _ in range(NUM_SF_ENGINES):
    e = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    e.configure({"Threads": 1, "Hash": 32})
    sf_engines.append(e)
    sf_queue.put(e)
print("Stockfish engines ready.")

def analyse_fen(fen):
    board = chess.Board(fen)
    eng   = sf_queue.get()
    try:
        info  = eng.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
        score = info["score"].white().score(mate_score=100000) or 0
        return fen, score
    finally:
        sf_queue.put(eng)

# ── Shard saving ───────────────────────────────────────────────────────────────
def get_starting_shard_id():
    existing = [
        int(f.split("_")[2].split(".")[0])
        for f in os.listdir(SHARD_DIR)
        if f.startswith("sp_shard_") and f.endswith(".pt")
    ]
    return max(existing) + 1 if existing else 0

shard_id = get_starting_shard_id()
X, STM, Y, Y_BLUNDER = [], [], [], []

def save_shard():
    global shard_id
    path = os.path.join(SHARD_DIR, f"sp_shard_{shard_id:04d}.pt")
    torch.save({
        "X":         torch.from_numpy(np.array(X,         dtype=np.float32)),
        "STM":       torch.from_numpy(np.array(STM,       dtype=np.float32)),
        "Y":         torch.from_numpy(np.array(Y,         dtype=np.float32)),
        "Y_blunder": torch.from_numpy(np.array(Y_BLUNDER, dtype=np.float32)),
    }, path)
    print(f"  Saved {path} ({len(X)} positions)")
    shard_id += 1
    X.clear(); STM.clear(); Y.clear(); Y_BLUNDER.clear()

# ── Main loop ──────────────────────────────────────────────────────────────────
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {
        "games_completed": 0,
        "total_positions": 0,
        "total_blunders": 0,
        "illegal_games": 0,
        "engine_none_games": 0,
        "white_wins": 0,
        "black_wins": 0,
        "draws": 0
    }

def save_progress(games, positions, blunders, illegal_games, engine_none_games,
                  white_wins, black_wins, draws):
    with open(PROGRESS_FILE, "w") as f:
        json.dump({
            "games_completed": games,
            "total_positions": positions,
            "total_blunders": blunders,
            "illegal_games": illegal_games,
            "engine_none_games": engine_none_games,
            "white_wins": white_wins,
            "black_wins": black_wins,
            "draws": draws
        }, f)

progress          = load_progress()
games_completed   = progress["games_completed"]
total_positions   = progress["total_positions"]
total_blunders    = progress["total_blunders"]
illegal_games     = progress.get("illegal_games", 0)
engine_none_games = progress.get("engine_none_games", 0)
white_wins        = progress.get("white_wins", 0)
black_wins        = progress.get("black_wins", 0)
draws             = progress.get("draws", 0)

print(f"Resuming from game {games_completed}/{NUM_GAMES}")

try:
    for game_num in range(games_completed, NUM_GAMES):
        fens, status, result = play_game(DEPTH)

        
        # Count results
        if isinstance(status, dict):
            reason = status.get("reason")
            if reason == "illegal_move":
                illegal_games += 1
                print(f"[ILLEGAL MOVE] game {game_num+1}: {status['uci']}")
                log_illegal_event({"game_num": game_num+1, **status})
                games_completed += 1
                continue
            elif reason == "engine_returned_none":
                engine_none_games += 1
                games_completed += 1
                continue
        else:
            # Both ok and benign cutoffs count result
            if result == "white_wins":
                white_wins += 1
            elif result == "black_wins":
                black_wins += 1
            else:
                draws += 1

        if len(fens) < 10:
            games_completed += 1
            if (game_num + 1) % 10 == 0:
                if X:
                    save_shard()
                blunder_pct = 100 * total_blunders / max(total_positions, 1)
                print(
                    f"Game {games_completed}/{NUM_GAMES} | "
                    f"positions: {total_positions} | "
                    f"W: {white_wins} B: {black_wins} D: {draws} | "
                    f"blunders: {total_blunders} ({blunder_pct:.1f}%) | "
                    f"illegal_games: {illegal_games} | "
                    f"engine_none: {engine_none_games}"
                )
                save_progress(
                    games_completed, total_positions, total_blunders,
                    illegal_games, engine_none_games,
                    white_wins, black_wins, draws
                )
            continue

        # ── Batch label with SF ────────────────────────────────────────────
        pending = []
        for fen in fens:
            board = chess.Board(fen)
            if len(board.piece_map()) <= MIN_PIECES:
                continue
            if board.fullmove_number < MIN_MOVE:
                continue
            pending.append(fen)

        if pending:
            results = {}
            with ThreadPoolExecutor(max_workers=NUM_SF_ENGINES) as ex:
                futures = {ex.submit(analyse_fen, fen): fen for fen in pending}
                for future in as_completed(futures):
                    fen, score = future.result()
                    results[fen] = score

            # ── Process positions ──────────────────────────────────────────
            prev_score = None

            for fen in pending:
                if fen not in results:
                    continue

                score = results[fen]
                if abs(score) > MAX_SCORE_CP:
                    continue

                score_norm = max(-1.0, min(1.0, score / 1000.0))
                board      = chess.Board(fen)

                # ── Error-based sampling ───────────────────────────────────
                nn_eval = get_nn_eval(board)
                if abs(nn_eval - score_norm) < ERROR_THRESHOLD:
                    continue

                # ── Blunder detection ──────────────────────────────────────
                is_blunder = False
                if prev_score is not None:
                    perspective = 1 if board.turn == chess.WHITE else -1
                    drop = perspective * (score - prev_score)
                    if drop < -BLUNDER_THRESHOLD:
                        is_blunder = True
                        total_blunders += 1

                x, stm = board_to_tensor(board)
                X.append(x)
                STM.append([stm])
                Y.append([score_norm])
                Y_BLUNDER.append([1.0 if is_blunder else 0.0])

                total_positions += 1
                prev_score = score

        games_completed += 1

        if (game_num + 1) % 10 == 0:
            if X:
                save_shard()
            blunder_pct = 100 * total_blunders / max(total_positions, 1)
            print(
                f"Game {games_completed}/{NUM_GAMES} | "
                f"positions: {total_positions} | "
                f"W: {white_wins} B: {black_wins} D: {draws} | "
                f"blunders: {total_blunders} ({blunder_pct:.1f}%) | "
                f"illegal_games: {illegal_games} | "
                f"engine_none: {engine_none_games}"
            )
            save_progress(
                games_completed, total_positions, total_blunders,
                illegal_games, engine_none_games,
                white_wins, black_wins, draws
            )

        if len(X) >= POSITIONS_PER_SHARD:
            save_shard()

    # Final flush
    if X:
        save_shard()

    print(f"\nDone!")
    print(f"  Games:         {games_completed}")
    print(f"  Positions:     {total_positions}")
    print(f"  White wins:    {white_wins}")
    print(f"  Black wins:    {black_wins}")
    print(f"  Draws:         {draws}")
    print(f"  Blunders:      {total_blunders} ({100*total_blunders/max(total_positions,1):.1f}%)")
    print(f"  Illegal games: {illegal_games}")
    print(f"  Engine none:   {engine_none_games}")

finally:
    for e in sf_engines:
        try:
            e.quit()
        except:
            pass
    save_progress(
        games_completed, total_positions, total_blunders,
        illegal_games, engine_none_games,
        white_wins, black_wins, draws
    )
    print("Engines shut down.")