from board2 import Board
from cpp_helper import get_best_move
import os
import sys


# Ensure the folder with onnxruntime.dll is in PATH before importing cpp_engine
dll_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
os.environ['PATH'] = dll_path + os.pathsep + os.environ['PATH']

import cpp_engine  # now should load properly
cpp_engine.init_book("Titans.bin")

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
# Evaluation
# --------------------------
def evaluate_board(board, color):
    score = 0
    for r in range(8):
        for c in range(8):
            piece = board.squares[r][c].piece
            if piece:
                score += piece.value
    return score if color == 'white' else -score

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
        # MVV-LVA
        return 1000 + (victim * 10) - attacker
    return 0

def order_moves(board, moves, mover, tt_move=None):
    """TT move first, then MVV-LVA"""
    ordered = []
    if tt_move and tt_move in moves:
        ordered.append(tt_move)
        moves = [m for m in moves if m != tt_move]
    # sort remaining moves by score
    ordered += sorted(moves, key=lambda m: move_score(board, m, mover), reverse=True)
    return ordered

# --------------------------
# Quiescence search
# --------------------------
def quiescence(board, color, maximizing_color, alpha, beta):
    stand_pat = evaluate_board(board, maximizing_color)
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    # Generate captures only without doing legal checks (pseudo-legal)
    for row in range(8):
        for col in range(8):
            sq = board.squares[row][col]
            piece = sq.piece
            if not piece or piece.color != color:
                continue

            # generate pseudo-legal moves (no inner make/undo)
            moves = board.ai_calc_moves(row, col, legal_only=False)
            # filter to captures
            moves = [m for m in moves if board.squares[m.final.row][m.final.col].piece]

            for move in moves:
                # single apply
                captured, prev_moved, prev_last, moved_pieces = board.apply_move(piece, move)

                # Quick legality check (king not left in check)
                # get king pos for mover (after the move, cached)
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
    """
    Negamax search with alpha-beta pruning and transposition table.
    Does NOT call is_checkmate / is_stalemate internally.
    King safety is checked per move using square_attacked only.
    """
    opp = opponent_of(color)
    bh = board.zobrist
    alpha_orig = alpha

    # -------------------
    # Transposition Table Lookup
    # -------------------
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
        # extract move object for ordering
        if entry_best_move:
            tt_move = entry_best_move[1]  # best_move = (piece, move)

    # -------------------
    # Leaf node: use quiescence search instead of full is_checkmate
    # -------------------
    if depth == 0:
        return quiescence(board, color, maximizing_color, alpha, beta), None

    best_score = -float('inf')
    best_move = None

    # -------------------
    # Generate and search moves
    # -------------------
    for r in range(8):
        for c in range(8):
            sq = board.squares[r][c]
            piece = sq.piece
            if not piece or piece.color != color:
                continue

            moves = board.ai_calc_moves(r, c, legal_only=False)
            moves = order_moves(board, moves, piece, tt_move)

            for move in moves:
                # Apply move once
                captured, prev_moved, prev_last, moved_pieces = board.apply_move(piece, move)

                # Quick legality check: is king attacked after move?
                kpos = board.white_king_pos if color == 'white' else board.black_king_pos
                if kpos and board.square_attacked(kpos[0], kpos[1], opp):
                    board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)
                    continue

                # Recurse
                score, _ = negamax(board, depth-1, opp, maximizing_color, -beta, -alpha)
                score = -score

                # Undo move
                board.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)

                # Update best move
                if score > best_score:
                    best_score = score
                    best_move = (piece, move)

                alpha = max(alpha, score)
                if alpha >= beta:
                    break

    # -------------------
    # Store in Transposition Table
    # -------------------
    if best_score <= alpha_orig:
        flag = UPPERBOUND
    elif best_score >= beta:
        flag = LOWERBOUND
    else:
        flag = EXACT
    TT[bh] = (depth, best_score, flag, best_move)

    return best_score, best_move


# --------------------------
# Iterative deepening
# --------------------------
def find_best_move(gui_board, color, depth=2):
    """
    Finds the best move for AI using iterative deepening and negamax with Zobrist TT.
    Returns coordinates only: (init_row, init_col, final_row, final_col)
    """
    # 1️⃣ Copy the GUI board for search (fully independent, zobrist-consistent)
    board = Board()
    board.copy_from(gui_board)

    best_move = None

    # 2️⃣ Iterative deepening
    for d in range(1, depth + 1):
        alpha = -float('inf')
        beta = float('inf')
        score, move = negamax(board, d, color, color, alpha, beta)
        if move:
            best_move = move
        print(f"Depth {d} complete. Score = {score}")

    # 3️⃣ Return coordinates only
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


def find_best_move_cpp(gui_board, depth=5):
    """
    Finds the best move using the C++ engine and returns GUI-friendly coordinates:
    (init_row, init_col, final_row, final_col)
    """
    # Convert GUI board to engine bitboards
    bitboards, side, castling, ep_file = gui_board.to_bitboards()

    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)

    # Run engine search
    ai_move = board.search(depth)
    if ai_move is None:
        return None

    # Already in GUI coordinates; return directly
    return ai_move


def find_best_move_cpp_nn(gui_board, depth=5):
    """
    Finds the best move using the C++ engine with NN evaluation.
    Returns GUI-friendly coordinates: (init_row, init_col, final_row, final_col)
    """
    # Convert GUI board to engine bitboards
    bitboards, side, castling, ep_file = gui_board.to_bitboards()

    # Initialize C++ board
    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)

    # Run NN search
    move = board.search_nn(depth)
    if move is None:
        return None

    return move  # already (from_row, from_col, to_row, to_col) from pybind wrapper




















# def find_best_move(gui_board, color, depth=2):
#     # Create a fast search board and copy state
#     board = Board()             # new instance
#     board.copy_from(gui_board)  # copy current GUI board state

#     # Run negamax on the search board
#     score, best = negamax(board, depth, color, color, -float('inf'), float('inf'))

#     if best:
#         piece, move = best
#         if piece.color != color:
#             print("AI tried to return a wrong-color move! Ignoring.")
#             return None

#     return best













