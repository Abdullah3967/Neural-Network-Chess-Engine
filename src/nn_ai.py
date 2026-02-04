# nn_ai.py  -- search using neural-net evaluation (fallback to material eval)

from board2 import Board

# standard libs
import os
import math

# Try to import torch & load model

MODEL_FILENAME = os.path.join(os.path.dirname(__file__), "eval_model_latest.pt")
USE_NN = False
_nn_model = None

try:
    import torch
    import torch.nn as nn

    # --------------------------
    # Small in-file EvalNet
    # --------------------------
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

    # --------------------------
    # Load NN function
    # --------------------------
    def load_nn():
        global _nn_model, USE_NN

        if not os.path.exists(MODEL_FILENAME):
            print(f"NN model not found at {MODEL_FILENAME} -> using material fallback.")
            USE_NN = False
            return

        _nn_model = EvalNet()
        state = torch.load(MODEL_FILENAME, map_location="cpu")
        _nn_model.load_state_dict(state)
        _nn_model.eval()

        # --- TorchScript speedup (2–4× faster inference) ---
        try:
            _nn_model = torch.jit.script(_nn_model)
        except Exception:
            pass

        USE_NN = True
        print(f"Loaded NN model from {MODEL_FILENAME}")

    # actually call loader
    load_nn()

except Exception as e:
    USE_NN = False
    _nn_model = None
    print("Torch or model load failed, using material eval. Error:", str(e))

MATE_SCORE = 99999
DRAW_SCORE = 0



# --------------------------
# Transposition Table
# --------------------------

TT = {}
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

# --------------------------
# NN Evaluation Cache
# --------------------------

NN_CACHE = {}          # zobrist -> centipawn eval
NN_CACHE_MAX = 50000   # prevent runaway memory

# --------------------------
# Utility: convert Board -> NN tensor
# --------------------------

def nn_board_to_tensor(board: Board):
    x = [0.0] * 768

    name_to_idx = {
        "pawn": 0,
        "knight": 1,
        "bishop": 2,
        "Rook": 3,
        "Queen": 4,
        "king": 5
    }

    for r in range(8):
        for c in range(8):
            sq = board.squares[r][c]
            p = sq.piece
            if p is None:
                continue

            py_sq = (7 - r) * 8 + c
            nm = getattr(p, "name", None)
            if nm not in name_to_idx:
                continue

            base = name_to_idx[nm]
            color_offset = 0 if p.color == 'white' else 6
            idx = (base + color_offset) * 64 + py_sq
            x[idx] = 1.0

    stm = 1.0 if getattr(board, "side_to_move", "white") == "white" else 0.0
    return x, stm

# --------------------------
# Evaluation (NN + cache)
# --------------------------

def evaluate_board(board: Board, maximizing_color: str):

    # --- Neural net path with cache ---
    if USE_NN and _nn_model is not None:
        bh = board.zobrist

        # Cache hit
        if bh in NN_CACHE:
            cp = NN_CACHE[bh]
            return cp if maximizing_color == 'white' else -cp

        try:
            x, stm = nn_board_to_tensor(board)

            x_t = torch.tensor([x], dtype=torch.float32)
            stm_t = torch.tensor([[stm]], dtype=torch.float32)

            with torch.no_grad():
                out = _nn_model(x_t, stm_t).item()

            cp = float(out) * 1000.0  # normalized -> centipawns

            # Store in cache
            if len(NN_CACHE) > NN_CACHE_MAX:
                NN_CACHE.clear()
            NN_CACHE[bh] = cp

            return cp if maximizing_color == 'white' else -cp

        except Exception:
            pass

    # --- Material fallback ---
    mat = 0.0
    for r in range(8):
        for c in range(8):
            p = board.squares[r][c].piece
            if p:
                mat += p.value * 100.0

    return mat if maximizing_color == 'white' else -mat

def opponent_of(color):
    return 'black' if color == 'white' else 'white'

# --------------------------
# Move ordering
# --------------------------

def move_score(board, move, mover):
    fr, fc = move.final.row, move.final.col
    target = board.squares[fr][fc].piece
    if target:
        victim = abs(target.value)
        attacker = abs(mover.value)
        return 1000 + (victim * 10) - attacker
    return 0

def order_moves(board, moves, mover, tt_move=None):
    ordered = []
    if tt_move and tt_move in moves:
        ordered.append(tt_move)
        moves = [m for m in moves if m != tt_move]
    ordered += sorted(moves, key=lambda m: move_score(board, m, mover), reverse=True)
    return ordered

# --------------------------
# Small helper: count attackers/defenders on target square
# --------------------------
def count_attackers_defenders(board: Board, target_row: int, target_col: int):
    """
    Returns (attackers_vals, defenders_vals)
    - attackers_vals: list of attacker piece values (as floats, piece.value) from the side that would capture (opponent)
    - defenders_vals: list of defender piece values (as floats) from the side owning the piece on the target square
    This uses ai_calc_moves(legal_only=False) to test reachability (cheap pseudo-legal).
    """
    attackers = []
    defenders = []
    target_piece = board.squares[target_row][target_col].piece
    if target_piece is None:
        # nothing on square -> attackers/defenders relative to 'none' -- return empty lists
        return attackers, defenders

    owner_color = target_piece.color
    opponent_color = opponent_of(owner_color)

    for r in range(8):
        for c in range(8):
            p = board.squares[r][c].piece
            if not p:
                continue
            moves = board.ai_calc_moves(r, c, legal_only=False)
            # if any move from this piece goes to target square, count it
            for m in moves:
                if m.final.row == target_row and m.final.col == target_col:
                    if p.color == owner_color:
                        defenders.append(abs(p.value))
                    else:
                        attackers.append(abs(p.value))
                    break

    return attackers, defenders

# --------------------------
# Quiescence search (keep NN for stand-pat)
# --------------------------

def quiescence(board, color, maximizing_color, alpha, beta):

    # --- USE NN for stand-pat (restore strength) ---
    stand_pat = evaluate_board(board, maximizing_color)

    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    # capture search
    for row in range(8):
        for col in range(8):
            sq = board.squares[row][col]
            piece = sq.piece
            if not piece or piece.color != color:
                continue

            moves = board.ai_calc_moves(row, col, legal_only=False)
            moves = [m for m in moves if board.squares[m.final.row][m.final.col].piece]

            for move in moves:
                captured, prev_moved, prev_last, moved_pieces = board.apply_move(piece, move)

                kpos = board.white_king_pos if piece.color == 'white' else board.black_king_pos
                if kpos is None or board.square_attacked(kpos[0], kpos[1], opponent_of(piece.color)):
                    board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)
                    continue

                score = -quiescence(board, opponent_of(color), maximizing_color, -beta, -alpha)
                board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)

                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score

    return alpha

# --------------------------
# Negamax with alpha-beta + TT
# --------------------------

def negamax(board, depth, color, maximizing_color, alpha, beta):
    opp = opponent_of(color)
    bh = board.zobrist
    alpha_orig = alpha

    tt_move = None
    if bh in TT:
        entry_depth, entry_score, entry_flag, entry_best_move = TT[bh]
        if entry_depth >= depth:
            if entry_flag == EXACT:
                return entry_score, entry_best_move
            elif entry_flag == LOWERBOUND:
                alpha = max(alpha, entry_score)
            elif entry_flag == UPPERBOUND:
                beta = min(beta, entry_score)
            if alpha >= beta:
                return entry_score, entry_best_move
        if entry_best_move:
            tt_move = entry_best_move[1]

    if depth == 0:
        return quiescence(board, color, maximizing_color, alpha, beta), None

    best_score = -math.inf
    best_move = None

    for r in range(8):
        for c in range(8):
            sq = board.squares[r][c]
            piece = sq.piece
            if not piece or piece.color != color:
                continue

            moves = board.ai_calc_moves(r, c, legal_only=False)
            moves = order_moves(board, moves, piece, tt_move)

            for move in moves:
                captured, prev_moved, prev_last, moved_pieces = board.apply_move(piece, move)

                # quick legality
                kpos = board.white_king_pos if color == 'white' else board.black_king_pos
                if kpos and board.square_attacked(kpos[0], kpos[1], opp):
                    board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)
                    continue

                # --- NEW: skip obvious immediate queen hangs ---
                # If the moved piece is a Queen, and after the move there exists at least one opponent
                # attacker on that square and there are zero defenders (no one can recapture), consider
                # this an immediate hang and skip this move.
                try:
                    nm = getattr(piece, "name", "")
                    if nm == "Queen":
                        tgt_r, tgt_c = move.final.row, move.final.col
                        attackers, defenders = count_attackers_defenders(board, tgt_r, tgt_c)
                        if len(attackers) > 0 and len(defenders) == 0:
                            # immediate obvious hang -> undo and skip
                            board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)
                            continue
                except Exception:
                    # be conservative: if helper fails, don't block the move
                    pass

                score, _ = negamax(board, depth - 1, opp, maximizing_color, -beta, -alpha)
                score = -score

                board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)

                if score > best_score:
                    best_score = score
                    best_move = (piece, move)

                alpha = max(alpha, score)
                if alpha >= beta:
                    break

    if best_score <= alpha_orig:
        flag = UPPERBOUND
    elif best_score >= beta:
        flag = LOWERBOUND
    else:
        flag = EXACT

    TT[bh] = (depth, best_score, flag, best_move)

    return best_score, best_move

# --------------------------
# Iterative deepening main
# --------------------------

def find_best_move(gui_board, color, depth=2):

    board = Board()
    board.copy_from(gui_board)

    best_move = None

    for d in range(1, depth + 1):
        alpha = -math.inf
        beta = math.inf
        score, move = negamax(board, d, color, color, alpha, beta)
        if move:
            best_move = move
        print(f"Depth {d} complete. Score = {score}")

    if best_move:
        _, move_obj = best_move
        if not move_obj:
            return None
        return (
            move_obj.initial.row,
            move_obj.initial.col,
            move_obj.final.row,
            move_obj.final.col
        )

    return None




