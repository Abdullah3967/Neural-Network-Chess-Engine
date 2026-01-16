# cpp_helper.py
import sys
import os
# Add the cppengine folder to sys.path
cpp_path = os.path.join(os.path.dirname(__file__), "cppengine")
if cpp_path not in sys.path:
    sys.path.append(cpp_path)
import cpp_engine

def get_best_move(py_board, depth=3):
    """
    Convert a Python board to C++ bitboards, call C++ search, return the best move.
    py_board: Your Python Board object
    depth: search depth
    """
    # Convert Python board to bitboards
    bitboards, side, castling, ep_file = py_board.to_bitboards()

    # Create C++ board and load state
    c_board = cpp_engine.Board()
    c_board.from_python(bitboards, side, castling, ep_file)

    # Search for best move in C++
    move = c_board.search(depth)

    # move is already a tuple: (from_row, from_col, to_row, to_col)
    return move
