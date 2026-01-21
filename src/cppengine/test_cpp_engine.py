import cpp_engine

def print_moves(moves):
    for m in moves:
        print(f"From {m.from_sq} -> To {m.to_sq}")

def test_castling():
    print("=== CASTLING TEST ===")
    board = cpp_engine.Board()

    bitboards = [
        0x0,        # white pawns
        0x0,        # white knights
        0x0,        # white bishops
        0x81,       # white rooks a1, h1
        0x0,        # white queen
        0x10,       # white king e1
        0x0,        # black pawns
        0x0,        # black knights
        0x0,        # black bishops
        0x8100000000000000,  # black rooks a8, h8
        0x0,        # black queen
        0x1000000000000000,  # black king e8
    ]

    side = 0
    castling = 0b1111
    ep_file = -1

    board.from_python(bitboards, side, castling, ep_file)
    moves = board.generate_moves()

    print(f"White moves including castling ({len(moves)} moves):")
    print_moves(moves)

def test_en_passant():
    print("=== EN PASSANT TEST ===")
    board = cpp_engine.Board()

    # White pawn on e5 (square 36)
    # Black pawn on d5 (square 35) that just moved from d7
    bitboards = [0] * 12
    bitboards[0] = 1 << 36   # white pawn e5
    bitboards[5] = 1 << 4    # white king e1
    bitboards[6] = 1 << 35   # black pawn d5
    bitboards[11] = 1 << 60  # black king e8

    side = 0        # white to move
    castling = 0
    ep_file = 3     # file 'd'

    board.from_python(bitboards, side, castling, ep_file)
    moves = board.generate_moves()

    print(f"White moves including en-passant ({len(moves)} moves):")
    print_moves(moves)

def main():
    test_castling()
    print()
    test_en_passant()

if __name__ == "__main__":
    main()
