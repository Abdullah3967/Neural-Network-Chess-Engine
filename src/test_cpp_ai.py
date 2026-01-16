# test_cpp_ai.py (create temporarily in the same folder as ai.py)
from board2 import Board  # your Python board class
from ai import find_best_move_cpp
from piece import *

board = Board()
# optionally set up a few pieces manually for testing
board.squares[6][4].piece = Pawn('white')  # example

move = find_best_move_cpp(board, depth=2)
print("C++ AI move:", move)
