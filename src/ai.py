import os


# Ensure the folder with onnxruntime.dll is in PATH before importing cpp_engine
dll_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
os.environ["PATH"] = dll_path + os.pathsep + os.environ["PATH"]

import cpp_engine


def find_best_move_cpp_nn(gui_board, depth=5):
    # Convert GUI board to engine bitboards
    bitboards, side, castling, ep_file = gui_board.to_bitboards()

    # Initialize C++ board
    board = cpp_engine.Board()
    board.from_python(bitboards, side, castling, ep_file)
    board.clear_game_history()

    # Pass current position hash history
    for zobrist_hash in gui_board.cpp_hash_history:
        board.push_position_hash(zobrist_hash)

    move = board.search_nn(depth)
    if move is None:
        return None

    return move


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


def update_cpp_hash_history(gui_board): #3 fold repetition
    bitboards, side, castling, ep_file = gui_board.to_bitboards()
    tmp = cpp_engine.Board()
    tmp.from_python(bitboards, side, castling, ep_file)
    h = tmp.get_current_hash()
    gui_board.cpp_hash_history.append(h)
