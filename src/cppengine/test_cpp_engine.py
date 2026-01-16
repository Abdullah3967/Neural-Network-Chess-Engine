import cpp_engine

def main():
    board = cpp_engine.Board()

    # Standard chess starting position bitboards
    # White: P,N,B,R,Q,K  Black: P,N,B,R,Q,K
    bitboards = [
        0x000000000000FF00,  # white pawns
        0x0000000000000042,  # white knights
        0x0000000000000024,  # white bishops
        0x0000000000000081,  # white rooks
        0x0000000000000008,  # white queen
        0x0000000000000010,  # white king
        0x00FF000000000000,  # black pawns
        0x4200000000000000,  # black knights
        0x2400000000000000,  # black bishops
        0x8100000000000000,  # black rooks
        0x0800000000000000,  # black queen
        0x1000000000000000,  # black king
    ]
    side = 0           # white to move
    castling = 0b1111  # all castling rights
    ep_file = -1       # no en-passant

    board.from_python(bitboards, side, castling, ep_file)

    # Generate moves
    moves = board.generate_moves()
    print(f"Generated {len(moves)} moves:")
    for m in moves:
        print(m)

    # Run search to depth 2
    best_move = board.search(2)
    print("Best move (from C++ engine):", best_move)

if __name__ == "__main__":
    main()

