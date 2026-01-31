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
    # Small in-file EvalNet with same shape as training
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
        USE_NN = True
        print(f"Loaded NN model from {MODEL_FILENAME}")

    load_nn()
except Exception as e:
    # Torch missing or load failed -> fall back to material
    USE_NN = False
    _nn_model = None
    print("Torch or model load failed, using material eval. Error:", str(e))


MATE_SCORE = 99999
DRAW_SCORE = 0

# --------------------------
# Transposition Table
# --------------------------
TT = {}  # global: hash(board) -> (depth, score, flag, best_move)
EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2


# --------------------------
# Utility: convert your Board -> 768 + stm (match training encoding)
# --------------------------
def nn_board_to_tensor(board: Board):
    """
    Build numpy-like 768 vector and stm float from your Board object.
    Returns (x, stm) where:
     - x: list/array length 768 (12 * 64)
     - stm: float (1.0 if white to move else 0.0)
    Indexing: white pawn..king = indices 0..5, black pawn..king = 6..11
    Square mapping: a1=0 .. h8=63  (so python-chess ordering)
    """
    x = [0.0] * 768
    # mapping of piece.name -> index used in training
    name_to_idx = {
        "pawn": 0,
        "knight": 1,
        "bishop": 2,
        "Rook": 3,   # matches your Piece name capitalization
        "Queen": 4,
        "king": 5
    }
    for r in range(8):
        for c in range(8):
            sq = board.squares[r][c]
            p = sq.piece
            if p is None:
                continue
            # convert (r,c) to python-chess square index: a1=0 corresponds to (7,0)
            py_sq = (7 - r) * 8 + c
            nm = getattr(p, "name", None)
            if nm is None:
                continue
            if nm not in name_to_idx:
                # unknown piece name - skip
                continue
            base = name_to_idx[nm]
            color_offset = 0 if p.color == 'white' else 6
            idx = (base + color_offset) * 64 + py_sq
            x[idx] = 1.0
    stm = 1.0 if getattr(board, "side_to_move", "white") == "white" else 0.0
    return x, stm


# --------------------------
# Evaluation (now uses NN if available)
# --------------------------
def evaluate_board(board: Board, maximizing_color: str):
    """
    Return a score in *centipawns* from the perspective of maximizing_color.
    If NN available, return NN_pred * 1000 (because training normalized /1000).
    Otherwise fall back to simple material eval scaled to centipawns.
    """
    # Neural net path
    if USE_NN and _nn_model is not None:
        try:
            x, stm = nn_board_to_tensor(board)
            import torch
            x_t = torch.tensor([x], dtype=torch.float32)
            stm_t = torch.tensor([[stm]], dtype=torch.float32)
            with torch.no_grad():
                out = _nn_model(x_t, stm_t).item()  # normalized ~ [-1,1] corresponding to [-1000,1000] cp
            cp = float(out) * 1000.0  # convert back to centipawns (same scale used in training)
            # model output is from White's perspective; convert to maximizing_color perspective
            return cp if maximizing_color == 'white' else -cp
        except Exception as e:
            # something went wrong - fallback to material
            # print("NN eval failed, falling back to material eval:", e)
            pass

    # Material fallback (pawn ~100 cp)
    mat = 0.0
    for r in range(8):
        for c in range(8):
            p = board.squares[r][c].piece
            if p:
                # piece.value in your piece.py is pawn=1.0 etc; convert to cp
                mat += p.value * 100.0
    return mat if maximizing_color == 'white' else -mat


def opponent_of(color):
    return 'black' if color == 'white' else 'white'


# --------------------------
# Move ordering
# --------------------------
PIECE_SORT_VALUE = {
    'pawn':   1,
    'knight': 3,
    'bishop': 3,
    'Rook':   5,
    'Queen':  9,
    'king':   1000
}

def move_score(board, move, mover):
    fr, fc = move.final.row, move.final.col
    target = board.squares[fr][fc].piece
    if target:
        victim = abs(target.value)
        attacker = abs(mover.value)
        # MVV-LVA like but using value scale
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
# Quiescence search
# --------------------------
def quiescence(board, color, maximizing_color, alpha, beta):
    # stand pat: evaluation from maximizing_color perspective
    stand_pat = evaluate_board(board, maximizing_color)
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    # Generate pseudo-legal captures only
    for row in range(8):
        for col in range(8):
            sq = board.squares[row][col]
            piece = sq.piece
            if not piece or piece.color != color:
                continue

            # no legal_only so we generate pseudo-legal moves (fast)
            moves = board.ai_calc_moves(row, col, legal_only=False)
            # filter to captures
            moves = [m for m in moves if board.squares[m.final.row][m.final.col].piece]

            for move in moves:
                captured, prev_moved, prev_last, moved_pieces = board.apply_move(piece, move)

                # quick legality check: king cannot be in check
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
# Negamax with alpha-beta + TT + Quiescence
# --------------------------
def negamax(board, depth, color, maximizing_color, alpha, beta):
    opp = opponent_of(color)
    bh = board.zobrist
    alpha_orig = alpha

    # TT lookup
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

                score, _ = negamax(board, depth - 1, opp, maximizing_color, -beta, -alpha)
                score = -score

                board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)

                if score > best_score:
                    best_score = score
                    best_move = (piece, move)

                alpha = max(alpha, score)
                if alpha >= beta:
                    break

    # store in TT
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
    """
    Finds the best move for AI using iterative deepening and negamax.
    Returns coordinates: (init_row, init_col, final_row, final_col)
    """
    # copy GUI board into a fresh Board for search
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


