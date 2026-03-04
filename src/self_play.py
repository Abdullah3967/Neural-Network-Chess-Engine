# self_play.py
import torch
import numpy as np
import time
import os
from board2 import Board as GUIBoard
from ai import find_best_move_cpp_nn

# -------------------------
# Ensure C++ DLL is in PATH
# -------------------------
dll_path = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine"
os.environ['PATH'] = dll_path + os.pathsep + os.environ['PATH']

import cpp_engine

# -------------------------
# Initialize opening book
# -------------------------
cpp_engine.init_book(r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\M11.2.bin")

# -------------------------
# Directories
# -------------------------
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))
SHARD_DIR = os.path.join(SRC_FOLDER, "selfplayshards")
os.makedirs(SHARD_DIR, exist_ok=True)


# -------------------------
# Bitboard → 768 conversion
# -------------------------
def bitboards_to_768(bitboards):
    planes = np.zeros((12, 64), dtype=np.float32)

    for i, bb in enumerate(bitboards):
        for sq in range(64):
            if (bb >> sq) & 1:
                planes[i, sq] = 1.0

    return planes.reshape(-1)


# -------------------------
# Board integrity check
# -------------------------
def validate_board(gui_board):

    white_kings = 0
    black_kings = 0

    for r in range(8):
        for c in range(8):
            p = gui_board.squares[r][c].piece

            if p is None:
                continue

            if p.__class__.__name__ == "King":
                if p.color == "white":
                    white_kings += 1
                else:
                    black_kings += 1

    if white_kings != 1 or black_kings != 1:
        print("[DESYNC DETECTED] Invalid king count")
        return False

    return True


# -------------------------
# Game outcome
# -------------------------
def compute_outcome(gui_board):

    result = gui_board.is_game_over()

    if result == "white_wins":
        return 1.0

    elif result == "black_wins":
        return -1.0

    elif result == "stalemate":
        return 0.0

    return 0.0


# -------------------------
# Play one self-play game
# -------------------------
def play_one_game(depth=1, max_moves=100):

    gui_board = GUIBoard()
    positions = []
    move_counter = 0

    while gui_board.is_game_over() is None and move_counter < max_moves:

        # Save position BEFORE move
        bitboards, side, castling, ep_file = gui_board.to_bitboards()
        positions.append((bitboards, side))

        # Engine move
        move_tuple = find_best_move_cpp_nn(gui_board, depth=depth)

        if move_tuple is None:
            print("[ENGINE RETURNED NONE]")
            break

        if move_tuple == (7, 0, 7, 0):
            print("[ENGINE NULL MOVE DETECTED]")
            break

        init_r, init_c, fin_r, fin_c = move_tuple

        # Verify source square
        piece = gui_board.squares[init_r][init_c].piece
        if piece is None:
            print("[DESYNC] Engine tried moving empty square:", move_tuple)
            break

        # Apply move
        success = gui_board.apply_move_coords(init_r, init_c, fin_r, fin_c)
        if not success:
            print(f"[WARN] Invalid move {init_r},{init_c}->{fin_r},{fin_c}")
            break

        # Verify move applied
        moved_piece = gui_board.squares[fin_r][fin_c].piece
        if moved_piece is None:
            print("[DESYNC] Move applied but destination empty")
            break

        # Validate board
        if not validate_board(gui_board):
            print("[CRITICAL] Board corruption detected")
            break

        move_counter += 1
        if move_counter % 20 == 0:
            print("Move", move_counter)

    # If we hit the move limit, print a message
    if move_counter >= max_moves and gui_board.is_game_over() is None:
        print("[MOVE LIMIT REACHED] Declaring draw")

    # Compute game outcome
    outcome = compute_outcome(gui_board)

    # Print final result
    if outcome == 1.0:
        print("Game finished. Result: White wins")
    elif outcome == -1.0:
        print("Game finished. Result: Black wins")
    else:
        print("Game finished. Result: Draw")

    return positions, outcome
# -------------------------
# Save shard
# -------------------------
def save_shard_from_games(games, shard_name=None):

    X_list = []
    STM_list = []
    Y_list = []

    for positions, outcome in games:

        for bitboards, side in positions:

            x = bitboards_to_768(bitboards)

            stm = 1.0 if side == 0 else 0.0
            target = outcome if side == 0 else -outcome

            X_list.append(x)
            STM_list.append([stm])
            Y_list.append([target])

    if len(X_list) == 0:
        print("No positions generated. Aborting shard save.")
        return

    X = torch.tensor(np.stack(X_list), dtype=torch.float32)
    STM = torch.tensor(np.array(STM_list), dtype=torch.float32)
    Y = torch.tensor(np.array(Y_list), dtype=torch.float32)

    if shard_name is None:
        shard_name = f"selfplay_{int(time.time())}.pt"

    path = os.path.join(SHARD_DIR, shard_name)

    torch.save(
        {
            "X": X,
            "STM": STM,
            "Y": Y
        },
        path
    )

    print(f"Saved shard: {path}")
    print("Positions:", len(X_list))


# -------------------------
# Main training loop
# -------------------------
if __name__ == "__main__":

    NUM_GAMES = 20

    for i in range(NUM_GAMES):
        print(f"\nGame {i+1}/{NUM_GAMES}")

        # Play one game
        positions, outcome = play_one_game(depth=4, max_moves=100)

        # Generate a unique shard name for this game
        shard_name = f"selfplay_game_{i+1}_{int(time.time())}.pt"

        # Save shard for this single game
        save_shard_from_games([(positions, outcome)], shard_name)