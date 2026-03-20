from board2 import Board

import os
import sys
from move import Move


# Ensure the folder with onnxruntime.dll is in PATH before importing cpp_engine
dll_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
os.environ['PATH'] = dll_path + os.pathsep + os.environ['PATH']

import cpp_engine  # now should load properly


def find_best_move_cpp(gui_board, depth=5):
   
    # Finds the best move using the C++ engine and returns GUI-friendly coordinates:
    # (init_row, init_col, final_row, final_col)
    
    # Convert GUI board to engine bitboards
    bitboards, side, castling, ep_file = gui_board.to_bitboards()
    # Debug — print pawn bitboards
    print(f"White pawns bitboard: {bin(bitboards[0])}")
    print(f"Black pawns bitboard: {bin(bitboards[6])}")
    print(f"Side to move: {side}")

    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)

    # Run engine search
    ai_move = board.search(depth)
    if ai_move is None:
        return None

    # Already in GUI coordinates; return directly
    return ai_move


def find_best_move_cpp_nn(gui_board, depth=5):
   
    # Finds the best move using the C++ engine with NN evaluation.
    # Returns GUI-friendly coordinates: (init_row, init_col, final_row, final_col)
   
    # Convert GUI board to engine bitboards
    bitboards, side, castling, ep_file = gui_board.to_bitboards()

    # Initialize C++ board
    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)
 # Build C++ hash history from position history
    # We replay each position through C++ to get consistent hashes
    board.clear_game_history()
    
    # Pass current position hash history
    for zobrist_hash in gui_board.cpp_hash_history:
        board.push_position_hash(zobrist_hash)
    # Run NN search
    move = board.search_nn(depth)
    if move is None:
        return None

    return move  # already (from_row, from_col, to_row, to_col) from pybind wrapper

def find_best_move_cpp_nn_experimental(gui_board, depth=5):
    bitboards, side, castling, ep_file = gui_board.to_bitboards()

    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)
    board.clear_game_history()

    for zobrist_hash in gui_board.cpp_hash_history:
        board.push_position_hash(zobrist_hash)

    move = board.search_nn_experimental(depth)
    if move is None:
        return None

    return move

def update_cpp_hash_history(gui_board):
    # """Compute C++ hash for current position and add to history."""
    bitboards, side, castling, ep_file = gui_board.to_bitboards()
    tmp = cpp_engine.Board()
    tmp.from_python(bitboards, side, castling, ep_file)
    h = tmp.get_current_hash()
    gui_board.cpp_hash_history.append(h)








