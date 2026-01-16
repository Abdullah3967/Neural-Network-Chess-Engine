import cpp_engine

# Create Board instance
b = cpp_engine.Board()
print("Methods available:", dir(b))

# Dummy bitboards and game state
bitboards = [0] * 12  # 12 empty bitboards
side = 0              # 0=white, 1=black
castling = 0b1111     # all castling rights
ep_file = -1          # no en passant

b.from_python(bitboards, side, castling, ep_file)

# Call search (depth 1)
move = b.search(1)
print("Move returned from C++ search:", move)
