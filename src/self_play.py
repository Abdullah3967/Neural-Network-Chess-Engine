# selfplay_headless.py
import torch
import numpy as np
import time
import os
from board2 import Board as GUIBoard
from ai import find_best_move_cpp_nn
dll_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
os.environ['PATH'] = dll_path + os.pathsep + os.environ['PATH']

import cpp_engine  # now should load properly




SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR = os.path.join(SRC_FOLDER, "selfplayshards")
os.makedirs(SHARD_DIR, exist_ok=True)


# -------------------------
# Bitboard → 768 helper
# -------------------------
def bitboards_to_768(bitboards):
    """
    bitboards: iterable of 12 uint64 bitboards
    returns numpy array shape (768,)
    """
    planes = np.zeros((12, 64), dtype=np.float32)

    for i, bb in enumerate(bitboards):
        for sq in range(64):
            if (bb >> sq) & 1:
                planes[i, sq] = 1.0

    return planes.reshape(-1)


# -------------------------
# Game outcome mapping
# -------------------------
def compute_outcome(gui_board):
    result = gui_board.is_game_over()

    if result == "white_wins":
        return 1.0
    elif result == "black_wins":
        return -1.0
    elif result == "stalemate":
        return 0.0
    else:
        return 0.0


# -------------------------
# Self-play single game
# -------------------------
def play_one_game(depth=1, max_moves=600):
    gui_board = GUIBoard()
    positions = []

    while gui_board.is_game_over() is None and len(positions) < max_moves:

        # Record position BEFORE move
        bitboards, side, castling, ep_file = gui_board.to_bitboards()
        positions.append((bitboards, side))

        # Always use C++ engine
        move_tuple = find_best_move_cpp_nn(gui_board, depth=depth)

        if move_tuple is None:
            break

        init_r, init_c, fin_r, fin_c = move_tuple
        gui_board.apply_move_coords(init_r, init_c, fin_r, fin_c)

    outcome = compute_outcome(gui_board)
    return positions, outcome


# -------------------------
# Save shard
# -------------------------
def save_shard_from_games(games, shard_name=None):

    X_list, STM_list, Y_list = [], [], []

    for positions, outcome in games:
        for bitboards, side in positions:

            x = bitboards_to_768(bitboards)

            # side: 0 = white, 1 = black (your convention)
            stm = 1.0 if side == 0 else 0.0

            target = outcome if side == 0 else -outcome

            X_list.append(x)
            STM_list.append([stm])
            Y_list.append([target])

    if len(X_list) == 0:
        print("No positions generated. Aborting shard save.")
        return

    X = torch.tensor(np.stack(X_list), dtype=torch.float32)
    STM = torch.tensor(np.array(STM_list, dtype=np.float32))
    Y = torch.tensor(np.array(Y_list, dtype=np.float32))

    if shard_name is None:
        shard_name = f"selfplay_{int(time.time())}.pt"

    path = os.path.join(SHARD_DIR, shard_name)

    torch.save({
        "X": X,
        "STM": STM,
        "Y": Y
    }, path)

    print("Saved shard:", path)
    print("Positions:", len(X_list))


# -------------------------
# Main
# -------------------------
if __name__ == "__main__":

    games = []

    for i in range(20):
        print(f"Game {i+1}/20")
        positions, outcome = play_one_game(depth=4)
        games.append((positions, outcome))

    save_shard_from_games(games)