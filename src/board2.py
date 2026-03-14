# board2.py - lightweight fast board for AI search (with castling)
from constants import *
from square import Square
from piece import *
from move import Move
import random
import numpy as np
import chess as chess
import chess.syzygy
 
# --------------------------
# Zobrist hashing constants
# --------------------------
PIECE_TYPES = ['Pawn', 'Knight', 'Bishop', 'Rook', 'Queen', 'King']
COLORS = ['white', 'black']
SQUARES = 64  # 8x8 board

# random 64-bit numbers for pieces on squares
ZOBRIST_PIECES = {
    (ptype, color, sq): random.getrandbits(64)
    for ptype in PIECE_TYPES
    for color in COLORS
    for sq in range(SQUARES)
}

# random numbers for castling rights: (color, kingside/queenside)
ZOBRIST_CASTLING = {
    ('white', 'K'): random.getrandbits(64),
    ('white', 'Q'): random.getrandbits(64),
    ('black', 'K'): random.getrandbits(64),
    ('black', 'Q'): random.getrandbits(64),
}

# random numbers for en-passant file (0-7 columns)
ZOBRIST_EN_PASSANT = {col: random.getrandbits(64) for col in range(8)}

# random number for side to move
ZOBRIST_SIDE = random.getrandbits(64)

class Board:
    # direction/offset constants
    KNIGHT_OFFSETS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]
    KING_OFFSETS   = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    ORTH_DIRS      = [(-1,0),(1,0),(0,-1),(0,1)]
    DIAG_DIRS      = [(-1,-1),(-1,1),(1,-1),(1,1)]
    ALL_SLIDING    = ORTH_DIRS + DIAG_DIRS

    def __init__(self):
        # initialize empty squares and metadata
        self.squares = [[Square(r, c) for c in range(COLS)] for r in range(ROWS)]
        self.last_move = None

        # king cache (tuples or None)
        self.white_king_pos = None
        self.black_king_pos = None

        # populate starting pieces
        self._add_pieces('white')
        self._add_pieces('black')
        self.zobrist = 0
        self.castling_rights = {
            'white': {'K': True, 'Q': True},
            'black': {'K': True, 'Q': True}
        }
        self.en_passant_file = None
        self.side_to_move = 'white'
        self._init_zobrist()


        # store king positions for quick lookup
        self.white_king_pos = self.find_king_square('white')
        self.black_king_pos = self.find_king_square('black')
        self.position_history = []#3 fold repetition


    
    
    def apply_move_coords(self, init_r, init_c, fin_r, fin_c):
        """
        Self-play helper:
        Applies a move using coordinates returned by C++ engine or Polyglot book.
        Safe: handles empty squares, castling, promotion, en-passant, and flips side.
        Returns True if move applied, False if invalid.
        """

        # 🔹 Get squares
        try:
            initial_sq = self.squares[init_r][init_c]
            final_sq   = self.squares[fin_r][fin_c]
        except IndexError:
            print(f"[WARN] Invalid coordinates {init_r},{init_c} -> {fin_r},{fin_c}")
            return False

        piece = initial_sq.piece

        # 🔹 If no piece at initial square, try final square (castling/promotion edge cases)
        if piece is None:
            piece = final_sq.piece
            if piece is None:
                # Optional: search nearby squares (1-cell radius)
                found = False
                for dr in [-1,0,1]:
                    for dc in [-1,0,1]:
                        r, c = init_r + dr, init_c + dc
                        if 0 <= r < 8 and 0 <= c < 8:
                            neighbor = self.squares[r][c].piece
                            if neighbor is not None:
                                piece = neighbor
                                init_r, init_c = r, c
                                initial_sq = self.squares[init_r][init_c]
                                found = True
                                break
                    if found:
                        break
            if piece is None:
                print(f"[WARN] No piece found at or near {init_r},{init_c}. Skipping move.")
                return False

        # 🔹 Build move object
        move_obj = Move(initial_sq, final_sq)

        # 🔹 Handle en-passant manually like in move/apply_move
        if isinstance(piece, Pawn):
            if init_c != fin_c and final_sq.isempty():
                ep_target = self.squares[init_r][fin_c].piece
                if ep_target is not None:
                    self.squares[init_r][fin_c].piece = None

        # 🔹 Handle castling like in move/apply_move
        if isinstance(piece, King):
            if abs(fin_c - init_c) == 2:
                if fin_c < init_c:  # queenside
                    rook_from, rook_to = 0, fin_c + 1
                else:               # kingside
                    rook_from, rook_to = 7, fin_c - 1
                rook = self.squares[init_r][rook_from].piece
                if isinstance(rook, Rook):
                    self.squares[init_r][rook_from].piece = None
                    self.squares[init_r][rook_to].piece = rook
                    rook.moved = True

            # Always clear castling rights for that color
            self.castling_rights[piece.color]['K'] = False
            self.castling_rights[piece.color]['Q'] = False

        # 🔹 Move piece
        self.squares[fin_r][fin_c].piece = piece
        self.squares[init_r][init_c].piece = None

        # 🔹 Pawn promotion
        if isinstance(piece, Pawn) and (fin_r == 0 or fin_r == 7):
            promoted = Queen(piece.color)
            self.squares[fin_r][fin_c].piece = promoted
            promoted.moved = True

        piece.moved = True

       

        return True
        
    def generate_legal_moves(self):
        moves = []
        color = self.side_to_move
        for r in range(8):
            for c in range(8):
                p = self.squares[r][c].piece
                if p and p.color == color:
                    moves.extend(self.ai_calc_moves(r, c, legal_only=True))
        return moves

    def to_fen(self):
        fen_rows = []

        for r in range(8):
            empty = 0
            row_str = ""
            for c in range(8):
                p = self.squares[r][c].piece
                if p is None:
                    empty += 1
                else:
                    if empty > 0:
                        row_str += str(empty)
                        empty = 0

                    letter_map = {
                        "pawn":   "p",
                        "knight": "n",
                        "bishop": "b",
                        "rook":   "r",  # ← fixed
                        "queen":  "q",  # ← fixed
                        "king":   "k"
                    }
                    ch = letter_map[p.name]
                    if p.color == "white":
                        ch = ch.upper()
                    row_str += ch

            if empty > 0:
                row_str += str(empty)

            fen_rows.append(row_str)

        board_part = "/".join(fen_rows)

        side = "w" if self.side_to_move == "white" else "b"

        castling = ""
        if self.castling_rights["white"]["K"]: castling += "K"
        if self.castling_rights["white"]["Q"]: castling += "Q"
        if self.castling_rights["black"]["K"]: castling += "k"
        if self.castling_rights["black"]["Q"]: castling += "q"
        if castling == "": castling = "-"

        if self.en_passant_file is None:
            ep = "-"
        else:
            file_char = chr(ord('a') + self.en_passant_file)
            rank = "6" if self.side_to_move == "white" else "3"
            ep = file_char + rank

        return f"{board_part} {side} {castling} {ep} 0 1"

    def get_position_key(self):
        """FEN without move counters — for repetition detection."""
        fen = self.to_fen()
        parts = fen.split(" ")
        return " ".join(parts[:4])  # board + side + castling + ep only


        

    
        


    # ----------------------
    # Setup helpers
    # ----------------------
    def _init_zobrist(self):
        h = 0
        for r in range(8):
            for c in range(8):
                piece = self.squares[r][c].piece
                if piece:
                    sq = r * 8 + c
                    h ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, sq)]
        # side
        if self.side_to_move == 'black':
            h ^= ZOBRIST_SIDE
        # castling
        for color in ['white','black']:
            for side in ['K','Q']:
                if self.castling_rights[color][side]:
                    h ^= ZOBRIST_CASTLING[(color, side)]
        self.zobrist = h

    def _add_pieces(self, color):
        row_pawn, row_other = (6,7) if color=='white' else (1,0)

        # pawns
        for col in range(COLS):
            self.squares[row_pawn][col].piece = Pawn(color)

        # knights
        self.squares[row_other][1].piece = Knight(color)
        self.squares[row_other][6].piece = Knight(color)

        # bishops
        self.squares[row_other][2].piece = Bishop(color)
        self.squares[row_other][5].piece = Bishop(color)

        # rooks
        self.squares[row_other][0].piece = Rook(color)
        self.squares[row_other][7].piece = Rook(color)

        # queen
        self.squares[row_other][3].piece = Queen(color)

        # king
        king = King(color)
        self.squares[row_other][4].piece = king
        if color == 'white':
            self.white_king = king
        else:
            self.black_king = king

    # ----------------------
    # Basic public helpers used by GUI / game code
    # ----------------------
    def valid_move(self, piece, move):
        """Return True if move is in piece.moves (piece.moves expected to be set externally)."""
        return move in piece.moves

    def set_en_passant_true(self, piece):
        """Mark piece as en_passant true and clear for others (same logic as original)."""
        if not isinstance(piece, Pawn):
            return
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if isinstance(p, Pawn):
                    p.en_passant = False
        piece.en_passant = True

    def castling(self, initial, final):
        """Return True if a king move of 2 files (used by some callers)."""
        return abs(initial.col - final.col) == 2

    def check_promotion(self, piece, final):
        """Promote pawn to Queen if it reached last rank (used by GUI move)."""
        if isinstance(piece, Pawn) and (final.row == 0 or final.row == 7):
            self.squares[final.row][final.col].piece = Queen(piece.color)
    def move(self, piece, move, testing=False):
        """
        Non-search move used by GUI/human play. This performs captures, en-passant,
        promotion (via check_promotion) and castling by moving rook directly.
        """
        initial = move.initial
        final = move.final
        en_passant_empty = self.squares[final.row][final.col].isempty()

        # Remove from origin and place at destination (basic)
        self.squares[initial.row][initial.col].piece = None
        self.squares[final.row][final.col].piece = piece

        # Pawn: en-passant capture detection or promotion
        if isinstance(piece, Pawn):
            difference = final.col - initial.col
            if difference != 0 and en_passant_empty:
                self.squares[initial.row][initial.col + difference].piece = None
                self.squares[final.row][final.col].piece = piece
            else:
                self.check_promotion(piece, final)

        # King: castling rook move + clear all castling rights for that color
        if isinstance(piece, King):
            if self.castling(initial, final) and not testing:
                diff = final.col - initial.col
                rook_col      = 0 if diff < 0 else 7
                rook_dest_col = 3 if diff < 0 else 5
                rook = self.squares[initial.row][rook_col].piece
                if isinstance(rook, Rook):
                    self.squares[initial.row][rook_col].piece = None
                    self.squares[initial.row][rook_dest_col].piece = rook
                    rook.moved = True
            # Always clear castling rights when king moves
            self.castling_rights[piece.color]['K'] = False
            self.castling_rights[piece.color]['Q'] = False

        # Rook move clears that side's castling right
        if isinstance(piece, Rook):
            if piece.color == 'white':
                if initial.col == 0:   self.castling_rights['white']['Q'] = False
                elif initial.col == 7: self.castling_rights['white']['K'] = False
            else:
                if initial.col == 0:   self.castling_rights['black']['Q'] = False
                elif initial.col == 7: self.castling_rights['black']['K'] = False

        piece.moved = True
        try:
            piece.clear_moves()
        except Exception:
            pass

        self.last_move = move
        self.position_history.append(self.get_position_key())

    # ----------------------
    # Game end checks
    # ----------------------
    def is_checkmate(self, color):
        king = self.white_king if color == 'white' else self.black_king

        # find king square
        king_square = None
        for r in range(ROWS):
            for c in range(COLS):
                if self.squares[r][c].piece == king:
                    king_square = self.squares[r][c]
                    break
            if king_square:
                break

        # if king not on board, cannot be checkmate
        if king_square is None:
            return False

        # if king not currently in check -> not checkmate
        dummy_move = Move(king_square, king_square)
        if not self.ai_in_check(king, dummy_move):
            return False

        # any legal move escaping check?
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if p and p.color == color:
                    legal_moves = self.ai_calc_moves(r, c, legal_only=True)
                    for mv in legal_moves:
                        if not self.ai_in_check(p, mv):
                            return False
        return True


    def is_stalemate(self, color):
        king = self.white_king if color == 'white' else self.black_king

        king_square = None
        for r in range(ROWS):
            for c in range(COLS):
                if self.squares[r][c].piece == king:
                    king_square = self.squares[r][c]
                    break
            if king_square:
                break

        # if king not on board, cannot be stalemate
        if king_square is None:
            return False

        # if king in check -> not stalemate
        dummy_move = Move(king_square, king_square)
        if self.ai_in_check(king, dummy_move):
            return False

        # any legal move exists?
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if p and p.color == color:
                    legal_moves = self.ai_calc_moves(r, c, legal_only=True)
                    for mv in legal_moves:
                        if not self.ai_in_check(p, mv):
                            return False
        return True


    def is_game_over(self):
        # don't do checks before any moves (avoids premature stalemate)
        if self.last_move is None:
            return None
        
        if self.is_threefold_repetition:
            return "draw_repetition"

        if self.is_checkmate('white'):
            return "black_wins"
        if self.is_checkmate('black'):
            return "white_wins"
        if self.is_stalemate('white') or self.is_stalemate('black'):
            return "stalemate"
        return None
    
    @property
    def is_threefold_repetition(self):
        if len(self.position_history) < 8:
            return False
        current = self.get_position_key()
        return self.position_history.count(current) >= 3


    # ----------------------
    # Utility / helpers (attack detection, king lookup)
    # ----------------------
    @staticmethod
    def opponent_of(color):
        return 'black' if color == 'white' else 'white'

    def find_king_square(self, color):
        """Return (r,c) position of king if cached or by scan."""
        attr = 'white_king_pos' if color == 'white' else 'black_king_pos'
        pos = getattr(self, attr, None)
        if pos:
            return pos
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if p and isinstance(p, King) and p.color == color:
                    setattr(self, attr, (r, c))
                    return (r, c)
        return None

    def square_attacked(self, tr, tc, by_color):
        """Return True if square (tr,tc) is attacked by side `by_color`."""
        # pawn attacks: check pawn source squares
        if by_color == 'white':
            pr = tr + 1
            for pc in (tc-1, tc+1):
                if Square.in_range(pr, pc):
                    p = self.squares[pr][pc].piece
                    if p and isinstance(p, Pawn) and p.color == 'white':
                        return True
        else:
            pr = tr - 1
            for pc in (tc-1, tc+1):
                if Square.in_range(pr, pc):
                    p = self.squares[pr][pc].piece
                    if p and isinstance(p, Pawn) and p.color == 'black':
                        return True

        # knights
        for dr, dc in self.KNIGHT_OFFSETS:
            r, c = tr + dr, tc + dc
            if not Square.in_range(r, c): 
                continue
            p = self.squares[r][c].piece
            if p and isinstance(p, Knight) and p.color == by_color:
                return True

        # orthogonal sliding (rook/queen)
        for dr, dc in self.ORTH_DIRS:
            r, c = tr + dr, tc + dc
            while Square.in_range(r, c):
                p = self.squares[r][c].piece
                if p:
                    if p.color == by_color and (isinstance(p, Rook) or isinstance(p, Queen)):
                        return True
                    break
                r += dr; c += dc

        # diagonal sliding (bishop/queen)
        for dr, dc in self.DIAG_DIRS:
            r, c = tr + dr, tc + dc
            while Square.in_range(r, c):
                p = self.squares[r][c].piece
                if p:
                    if p.color == by_color and (isinstance(p, Bishop) or isinstance(p, Queen)):
                        return True
                    break
                r += dr; c += dc

        # adjacent king
        for dr, dc in self.KING_OFFSETS:
            r, c = tr + dr, tc + dc
            if not Square.in_range(r, c):
                continue
            p = self.squares[r][c].piece
            if p and isinstance(p, King) and p.color == by_color:
                return True

        return False

    # ----------------------
    # Apply / undo for search (with castling/en-passant/promotion metadata)
    # ----------------------
    # ----------------------
# Apply / undo moves for AI (robust: en-passant, promotion, castling)

# ----------------------
    def apply_move(self, piece, move):
        self.zobrist ^= ZOBRIST_SIDE  # flip side to move

        moved_pieces = {piece: piece.moved}
        ir, ic = move.initial.row, move.initial.col
        fr, fc = move.final.row, move.final.col
        from_sq, to_sq = ir*8+ic, fr*8+fc
        color = piece.color

        # Save EP + castling for undo
        moved_pieces['_ep_file'] = self.en_passant_file
        moved_pieces['_castling_rights'] = {
            'white': self.castling_rights['white'].copy(),
            'black': self.castling_rights['black'].copy()
        }

        # Remove old en-passant hash
        if self.en_passant_file is not None:
            self.zobrist ^= ZOBRIST_EN_PASSANT[self.en_passant_file]
            self.en_passant_file = None

        captured = self.squares[fr][fc].piece
        prev_last = self.last_move

        # Remove moving piece from origin
        self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, from_sq)]
        # Remove captured piece
        if captured:
            self.zobrist ^= ZOBRIST_PIECES[(captured.__class__.__name__, captured.color, to_sq)]

        # --- Castling ---
        if isinstance(piece, King) and abs(fc - ic) == 2:
            if fc < ic:  # queenside
                rook_col, rook_dest_col = 0, fc+1
            else:  # kingside
                rook_col, rook_dest_col = 7, fc-1

            rook = self.squares[ir][rook_col].piece
            if isinstance(rook, Rook):
                moved_pieces[rook] = rook.moved
                moved_pieces['_castling'] = (rook, (ir, rook_col), (ir, rook_dest_col))
                self.zobrist ^= ZOBRIST_PIECES[(rook.__class__.__name__, rook.color, ir*8+rook_col)]
                self.zobrist ^= ZOBRIST_PIECES[(rook.__class__.__name__, rook.color, ir*8+rook_dest_col)]
                self.squares[ir][rook_dest_col].piece = rook
                self.squares[ir][rook_col].piece = None
                rook.moved = True

        # --- En-passant capture ---
        if isinstance(piece, Pawn) and ic != fc and self.squares[fr][fc].isempty():
            ep_cap = self.squares[ir][fc].piece
            moved_pieces['_en_passant'] = (ir, fc, ep_cap)
            self.zobrist ^= ZOBRIST_PIECES[(ep_cap.__class__.__name__, ep_cap.color, ir*8+fc)]
            self.squares[ir][fc].piece = None
            captured = ep_cap

        # --- Move piece ---
        self.squares[fr][fc].piece = piece
        self.squares[ir][ic].piece = None
        self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, to_sq)]

        # --- Promotion ---
        if isinstance(piece, Pawn) and (fr == 0 or fr == 7):
            promoted = Queen(piece.color)
            moved_pieces['_promotion'] = (piece, promoted)
            self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, to_sq)]
            self.zobrist ^= ZOBRIST_PIECES[('Queen', piece.color, to_sq)]
            self.squares[fr][fc].piece = promoted
            promoted.moved = True

        # --- Castling rights hashing ---
        if isinstance(piece, King):
            for side in ['K','Q']:
                if self.castling_rights[color][side]:
                    self.zobrist ^= ZOBRIST_CASTLING[(color, side)]
            self.castling_rights[color]['K'] = False
            self.castling_rights[color]['Q'] = False
        if isinstance(piece, Rook):
            if ir == (7 if color=='white' else 0):
                if ic == 0 and self.castling_rights[color]['Q']:
                    self.zobrist ^= ZOBRIST_CASTLING[(color,'Q')]
                    self.castling_rights[color]['Q'] = False
                elif ic == 7 and self.castling_rights[color]['K']:
                    self.zobrist ^= ZOBRIST_CASTLING[(color,'K')]
                    self.castling_rights[color]['K'] = False

        # --- En-passant file for double pawn push ---
        if isinstance(piece, Pawn) and abs(fr-ir) == 2:
            self.en_passant_file = ic
            self.zobrist ^= ZOBRIST_EN_PASSANT[ic]

        prev_moved = piece.moved
        if isinstance(piece, King):
            if color=='white': self.white_king_pos=(fr,fc)
            else: self.black_king_pos=(fr,fc)
        piece.moved = True
        self.last_move = move
        self.position_history.append(self.get_position_key())

        return captured, prev_moved, prev_last, moved_pieces


    def undo_move(self, piece, move, captured, prev_moved, prev_last, moved_pieces=None):
        if moved_pieces is None:
            moved_pieces = {}

        self.zobrist ^= ZOBRIST_SIDE  # flip back side

        # Remove current EP hash
        if self.en_passant_file is not None:
            self.zobrist ^= ZOBRIST_EN_PASSANT[self.en_passant_file]
            self.en_passant_file = None

        ir, ic = move.initial.row, move.initial.col
        fr, fc = move.final.row, move.final.col
        from_sq, to_sq = ir*8+ic, fr*8+fc

        # --- Promotion ---
        if '_promotion' in moved_pieces:
            orig_pawn, promoted_piece = moved_pieces['_promotion']
            if self.squares[fr][fc].piece is promoted_piece:
                self.squares[fr][fc].piece = orig_pawn
            self.zobrist ^= ZOBRIST_PIECES[('Queen', piece.color, to_sq)]
            self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, to_sq)]
            piece = orig_pawn

        # --- Remove piece from destination ---
        self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, to_sq)]
        # --- Restore captured ---
        if captured:
            self.zobrist ^= ZOBRIST_PIECES[(captured.__class__.__name__, captured.color, to_sq)]
        # --- Restore origin ---
        self.zobrist ^= ZOBRIST_PIECES[(piece.__class__.__name__, piece.color, from_sq)]
        self.squares[ir][ic].piece = piece
        self.squares[fr][fc].piece = captured
        piece.moved = moved_pieces.get(piece, prev_moved)

        # --- Castling ---
        if '_castling' in moved_pieces:
            rook, (r_init_r, r_init_c), (r_final_r, r_final_c) = moved_pieces['_castling']
            self.zobrist ^= ZOBRIST_PIECES[(rook.__class__.__name__, rook.color, r_final_r*8+r_final_c)]
            self.zobrist ^= ZOBRIST_PIECES[(rook.__class__.__name__, rook.color, r_init_r*8+r_init_c)]
            if self.squares[r_final_r][r_final_c].piece is rook:
                self.squares[r_final_r][r_final_c].piece = None
            self.squares[r_init_r][r_init_c].piece = rook
            rook.moved = moved_pieces.get(rook, rook.moved)

        # --- En-passant capture ---
        if '_en_passant' in moved_pieces:
            src_r, src_c, cap_piece = moved_pieces['_en_passant']
            self.zobrist ^= ZOBRIST_PIECES[(cap_piece.__class__.__name__, cap_piece.color, src_r*8+src_c)]
            self.squares[src_r][src_c].piece = cap_piece

        # --- Restore EP file ---
        if '_ep_file' in moved_pieces and moved_pieces['_ep_file'] is not None:
            self.en_passant_file = moved_pieces['_ep_file']
            self.zobrist ^= ZOBRIST_EN_PASSANT[self.en_passant_file]

        # --- Restore castling rights ---
        if '_castling_rights' in moved_pieces:
            for color in ['white','black']:
                for side in ['K','Q']:
                    if self.castling_rights[color][side] != moved_pieces['_castling_rights'][color][side]:
                        self.zobrist ^= ZOBRIST_CASTLING[(color, side)]
            self.castling_rights = moved_pieces['_castling_rights']

        # --- King positions ---
        if isinstance(piece, King):
            if piece.color=='white':
                self.white_king_pos=(ir,ic)
            else:
                self.black_king_pos=(ir,ic)

        self.last_move = prev_last


    # def undo_move(self, piece, move, captured, prev_moved, prev_last, moved_pieces=None):
    #     """
    #     Undo what apply_move did. Uses moved_pieces dict to restore castling, en-passant, promotion.
    #     Signature matches the older code so callers don't need to change.
    #     """
    #     if moved_pieces is None:
    #         moved_pieces = {}

    #     ir, ic = move.initial.row, move.initial.col
    #     fr, fc = move.final.row, move.final.col

    #     # ----------------------
    #     # If there was a promotion, restore the original pawn object
    #     # moved_pieces['_promotion'] = (orig_pawn, promoted_piece)
    #     # ----------------------
    #     if '_promotion' in moved_pieces:
    #         orig_pawn, promoted_piece = moved_pieces['_promotion']
    #         # if board currently has the promoted piece at final, replace it
    #         if self.squares[fr][fc].piece is promoted_piece:
    #             self.squares[fr][fc].piece = orig_pawn
    #         # also ensure 'piece' variable refers to the original pawn for restoration below
    #         piece = orig_pawn

    #     # ----------------------
    #     # Restore moving piece to initial square
    #     # ----------------------
    #     self.squares[ir][ic].piece = piece

    #     # Restore final square to captured piece (may be None)
    #     self.squares[fr][fc].piece = captured

    #     # restore moved flag for the moving piece
    #     try:
    #         piece.moved = moved_pieces[piece] if (piece in moved_pieces) else prev_moved
    #     except Exception:
    #         piece.moved = prev_moved

    #     # ----------------------
    #     # Undo castling if recorded
    #     # moved_pieces['_castling'] = (rook, (r_init_r, r_init_c), (r_final_r, r_final_c))
    #     # ----------------------
    #     if '_castling' in moved_pieces:
    #         rook, (r_init_r, r_init_c), (r_final_r, r_final_c) = moved_pieces['_castling']
    #         # if rook currently at final, clear it
    #         if self.squares[r_final_r][r_final_c].piece is rook:
    #             self.squares[r_final_r][r_final_c].piece = None
    #         # put rook back to its original square
    #         self.squares[r_init_r][r_init_c].piece = rook
    #         # restore rook moved flag if we saved it
    #         if rook in moved_pieces:
    #             rook.moved = moved_pieces[rook]

    #     # ----------------------
    #     # Undo en-passant capture if recorded
    #     # moved_pieces['_en_passant'] = (src_row, src_col, captured_piece)
    #     # ----------------------
    #     if '_en_passant' in moved_pieces:
    #         src_r, src_c, cap_piece = moved_pieces['_en_passant']
    #         self.squares[src_r][src_c].piece = cap_piece

    #     # ----------------------
    #     # Restore king cache if king moved
    #     # ----------------------
    #     if isinstance(piece, King):
    #         if piece.color == 'white':
    #             self.white_king_pos = (ir, ic)
    #         else:
    #             self.black_king_pos = (ir, ic)

    #     # restore last_move
    #     self.last_move = prev_last
# def apply_move(self, piece, move):
    #     """
    #     Apply a move for search. Returns (captured, prev_moved, prev_last, moved_pieces).
    #     moved_pieces is a dict storing extra metadata needed to undo:
    #     - moved_pieces[piece] = prev_moved_flag
    #     - optional keys: '_castling', '_en_passant', '_promotion'
    #     """
    #     # side to move flip
    #     self.zobrist ^= ZOBRIST_SIDE

    #     moved_pieces = {}
    #     # save moved flag for moving piece
    #     moved_pieces[piece] = piece.moved

    #     # convenience coords
    #     ir, ic = move.initial.row, move.initial.col
    #     fr, fc = move.final.row, move.final.col

    #     # what was on destination originally?
    #     captured = self.squares[fr][fc].piece

    #     # prev last move
    #     prev_last = self.last_move

    #     # ----------------------
    #     # Castling: if king moves two files, move rook now and record it
    #     # ----------------------
    #     if isinstance(piece, King) and abs(fc - ic) == 2:
    #         if fc < ic:
    #             rook_col = 0
    #             rook_dest_col = fc + 1
    #         else:
    #             rook_col = 7
    #             rook_dest_col = fc - 1

    #         rook = self.squares[ir][rook_col].piece
    #         if isinstance(rook, Rook):
    #             moved_pieces[rook] = rook.moved
    #             moved_pieces['_castling'] = (rook, (ir, rook_col), (ir, rook_dest_col))
    #             # move rook
    #             self.squares[ir][rook_dest_col].piece = rook
    #             self.squares[ir][rook_col].piece = None
    #             rook.moved = True

    #     # ----------------------
    #     # En-passant capture (pawn moves diagonally to an empty square)
    #     # If pawn moves diagonally and destination empty, captured pawn is behind the destination.
    #     # ----------------------
    #     if isinstance(piece, Pawn) and ic != fc and self.squares[fr][fc].isempty():
    #         # captured pawn sits at (ir, fc)
    #         ep_cap = self.squares[ir][fc].piece
    #         moved_pieces['_en_passant'] = (ir, fc, ep_cap)
    #         # remove it from board
    #         self.squares[ir][fc].piece = None
    #         # set captured variable so undo knows
    #         captured = ep_cap

    #     # ----------------------
    #     # Place moving piece on final square and clear origin
    #     # ----------------------
    #     self.squares[fr][fc].piece = piece
    #     self.squares[ir][ic].piece = None

    #     # ----------------------
    #     # Promotion -> auto-queen (record original pawn so undo can restore)
    #     # ----------------------
    #     if isinstance(piece, Pawn) and (fr == 0 or fr == 7):
    #         promoted = Queen(piece.color)
    #         moved_pieces['_promotion'] = (piece, promoted)
    #         self.squares[fr][fc].piece = promoted
    #         promoted.moved = True

    #     # save prev_moved and prev_last for undo
    #     prev_moved = piece.moved

    #     # update king cache if king moved
    #     if isinstance(piece, King):
    #         if piece.color == 'white':
    #             self.white_king_pos = (fr, fc)
    #         else:
    #             self.black_king_pos = (fr, fc)

    #     # mark moved & update last_move
    #     piece.moved = True
    #     self.last_move = move

    #     return captured, prev_moved, prev_last, moved_pieces


    # ----------------------
    # Fast legality check for AI (apply/undo)
    # ----------------------
    def ai_in_check(self, piece, move):
        # unpack all four values
        captured, prev_moved, prev_last, moved_pieces = self.apply_move(piece, move)

        # king position after move
        if isinstance(piece, King):
            kpos = (move.final.row, move.final.col)
        else:
            kpos = self.find_king_square(piece.color)

        incheck = False
        if kpos is not None:
            incheck = self.square_attacked(kpos[0], kpos[1], self.opponent_of(piece.color))

        # undo move with all four values
        self.undo_move(piece, move, captured, prev_moved, prev_last, moved_pieces)

        return incheck



    # ----------------------
    # Fast move generation for AI (legal_only filters by king safety)
    # ----------------------
    def ai_calc_moves(self, row, col, legal_only=True):
        piece = self.squares[row][col].piece
        if not piece:
            return []

        moves = []
        color = piece.color
        opp = self.opponent_of(color)

        def consider(m):
            if not legal_only:
                moves.append(m)
                return
            if not self.ai_in_check(piece, m):
                moves.append(m)

        # Pawn moves
        if isinstance(piece, Pawn):
            step = -1 if color=='white' else 1
            # forward
            r1 = row + step
            if Square.in_range(r1, col) and self.squares[r1][col].isempty():
                consider(Move(Square(row, col), Square(r1, col)))
                # double push
                r2 = row + 2*step
                if not piece.moved and Square.in_range(r2, col) and self.squares[r2][col].isempty():
                    consider(Move(Square(row, col), Square(r2, col)))
            # captures
            for dc in (-1, 1):
                r2, c2 = row + step, col + dc
                if Square.in_range(r2, c2) and self.squares[r2][c2].has_rival_piece(color):
                    consider(Move(Square(row, col), Square(r2, c2)))
            # en-passant (simple flag-based)
            enp_row = 3 if color == 'white' else 4
            target_row = 2 if color == 'white' else 5
            if row == enp_row:
                for dc in (-1, 1):
                    adj_c = col + dc
                    if Square.in_range(row, adj_c):
                        adj_piece = self.squares[row][adj_c].piece
                        if adj_piece and isinstance(adj_piece, Pawn) and adj_piece.color != color and getattr(adj_piece, 'en_passant', False):
                            consider(Move(Square(row, col), Square(target_row, adj_c)))

        # Knight
        elif isinstance(piece, Knight):
            for dr, dc in self.KNIGHT_OFFSETS:
                r2, c2 = row + dr, col + dc
                if Square.in_range(r2, c2) and self.squares[r2][c2].isempty_or_rival(color):
                    consider(Move(Square(row, col), Square(r2, c2)))

        # Sliding pieces (bishop, rook, queen)
        elif isinstance(piece, (Bishop, Rook, Queen)):
            if isinstance(piece, Bishop):
                dirs = self.DIAG_DIRS
            elif isinstance(piece, Rook):
                dirs = self.ORTH_DIRS
            else:
                dirs = self.ALL_SLIDING
            for dr, dc in dirs:
                r2, c2 = row + dr, col + dc
                while Square.in_range(r2, c2):
                    if self.squares[r2][c2].isempty():
                        consider(Move(Square(row, col), Square(r2, c2)))
                    elif self.squares[r2][c2].has_rival_piece(color):
                        consider(Move(Square(row, col), Square(r2, c2)))
                        break
                    else:
                        break
                    r2 += dr; c2 += dc

        # King (adjacent + castling)
        elif isinstance(piece, King):
            # adjacent
            for dr, dc in self.KING_OFFSETS:
                r2, c2 = row + dr, col + dc
                if Square.in_range(r2, c2) and self.squares[r2][c2].isempty_or_rival(color):
                    consider(Move(Square(row, col), Square(r2, c2)))

            # castling candidates (only if king not moved)
            if not piece.moved:
                # helper to check empty path and that king doesn't pass through check
                def path_clear_and_safe(start_col, end_col, king_pass_cols):
                    # must be empty between start_col..end_col inclusive
                    for cc in range(start_col, end_col + 1):
                        if self.squares[row][cc].has_piece():
                            return False
                    # ensure king is not in check on current and pass squares
                    for pc in king_pass_cols:
                        mv = Move(Square(row, col), Square(row, pc))
                        if self.ai_in_check(piece, mv):
                            return False
                    return True

                # queenside rook at col 0, king ends at col 2
                left_rook = self.squares[row][0].piece
                if isinstance(left_rook, Rook) and not left_rook.moved:
                    # squares between rook and king: 1,2,3 must be empty
                    # king passes through 3 then ends on 2, so test pass cols [3,2]
                    if path_clear_and_safe(1, 3, [3, 2]):
                        consider(Move(Square(row, col), Square(row, 2)))

                # kingside rook at col 7, king ends at col 6
                right_rook = self.squares[row][7].piece
                if isinstance(right_rook, Rook) and not right_rook.moved:
                    # squares 5,6 must be empty; king passes through 5 then lands on 6 -> test [5,6]
                    if path_clear_and_safe(5, 6, [5, 6]):
                        consider(Move(Square(row, col), Square(row, 6)))

        piece.moves = moves
        return moves
    
        # ----------------------
    # Fast copy/clone for AI search
    # ----------------------
    def copy_from(self, other):
        """
        Deep copy the board state from another Board instance (GUI board) to this board.
        Creates new Square and Piece objects to avoid shared references.
        Correctly rebuilds Zobrist hash from scratch to match copied state.
        """
        # 1️⃣ Create fresh squares
        self.squares = [[Square(r, c) for c in range(COLS)] for r in range(ROWS)]
        
        # 2️⃣ Reset king positions
        self.white_king = None
        self.black_king = None
        self.white_king_pos = None
        self.black_king_pos = None

        # 3️⃣ Copy last move
        self.last_move = other.last_move

        # 4️⃣ Copy pieces
        for r in range(ROWS):
            for c in range(COLS):
                p = other.squares[r][c].piece
                if p is None:
                    continue

                # New piece object
                cls = type(p)
                new_piece = cls(p.color)
                new_piece.moved = p.moved
                # Pawn en-passant flag
                if isinstance(p, Pawn):
                    new_piece.en_passant = getattr(p, 'en_passant', False)

                self.squares[r][c].piece = new_piece

                # Track kings
                if isinstance(new_piece, King):
                    if new_piece.color == 'white':
                        self.white_king = new_piece
                        self.white_king_pos = (r, c)
                    else:
                        self.black_king = new_piece
                        self.black_king_pos = (r, c)

        # 5️⃣ Copy castling rights
        self.castling_rights = {
            'white': other.castling_rights['white'].copy(),
            'black': other.castling_rights['black'].copy()
        }

        # 6️⃣ Copy en-passant file
        self.en_passant_file = other.en_passant_file

        # 7️⃣ Recompute Zobrist hash from scratch
        self.zobrist = 0
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if p:
                    self.zobrist ^= ZOBRIST_PIECES[(p.__class__.__name__, p.color, r*8+c)]

        # Castling rights hashing
        for color in ['white','black']:
            for side in ['K','Q']:
                if self.castling_rights[color][side]:
                    self.zobrist ^= ZOBRIST_CASTLING[(color, side)]

        # En-passant file hashing
        if self.en_passant_file is not None:
            self.zobrist ^= ZOBRIST_EN_PASSANT[self.en_passant_file]

        # Side to move hashing
        # Assuming 'other.next_player' exists (white/black)
        if getattr(other, 'next_player', 'white') == 'black':
            self.zobrist ^= ZOBRIST_SIDE

        # Optional: sanity check for debugging (remove in production)
        # self.integrity_check()

    # Optional debugging method
    def integrity_check(self):
        """
        Ensure no piece appears twice (especially pawns).
        Raises Exception if duplicate found.
        """
        seen = set()
        for r in range(ROWS):
            for c in range(COLS):
                p = self.squares[r][c].piece
                if p is not None:
                    pid = id(p)
                    if pid in seen:
                        raise Exception(f"Duplicate piece detected at {r},{c}")
                    seen.add(pid)


    def to_bitboards(self):
        """
        Convert the current board into 12 bitboards (uint64) + side, castling, en-passant.
        Bitboard mapping:
        0: White Pawns
        1: White Knights
        2: White Bishops
        3: White Rooks
        4: White Queens
        5: White King
        6: Black Pawns
        7: Black Knights
        8: Black Bishops
        9: Black Rooks
        10: Black Queens
        11: Black King
        """
        bitboards = [0] * 12

        piece_map = {
            ('pawn', 'white'): 0,
            ('knight', 'white'): 1,
            ('bishop', 'white'): 2,
            ('rook', 'white'): 3,
            ('queen', 'white'): 4,
            ('king', 'white'): 5,
            ('pawn', 'black'): 6,
            ('knight', 'black'): 7,
            ('bishop', 'black'): 8,
            ('rook', 'black'): 9,
            ('queen', 'black'): 10,
            ('king', 'black'): 11
        }

        for r in range(8):
            for c in range(8):
                sq = self.squares[r][c]
                p = sq.piece
                if p is None:
                    continue
                idx = piece_map[(p.name, p.color)]
                # 🔹 Flip row: engine row 0 = bottom (a1), GUI row 0 = top (a8)
                bit = 1 << ((7 - r) * 8 + c)
                bitboards[idx] |= bit

        # Side to move: 0 = white, 1 = black
        side = 0 if self.side_to_move == 'white' else 1

        # Castling rights: 4 bits [WK, WQ, BK, BQ]
        castling = 0
        if self.castling_rights['white']['K']:
            castling |= 1 << 0
        if self.castling_rights['white']['Q']:
            castling |= 1 << 1
        if self.castling_rights['black']['K']:
            castling |= 1 << 2
        if self.castling_rights['black']['Q']:
            castling |= 1 << 3

        # En-passant file: 0-7 or -1 if none
       # En-passant file: only set if enemy pawn can actually capture (polyglot rule)
        ep_file = -1
        if self.en_passant_file is not None:
            ep_col = self.en_passant_file
            # Determine which rank to check for adjacent enemy pawns
            if self.side_to_move == 'black':
                # White just did double push, check rank 4 (GUI row 4 = rank 5)
                # Enemy = black pawns, check if black pawn on adjacent file at rank 5
                check_row = 3  # GUI row 3 = rank 5
                enemy_pawn_idx = 6  # black pawns in bitboard
                ep_rank_bit = 4  # engine rank index for rank5
            else:
                # Black just did double push, check rank 5 (GUI row 3 = rank 4)
                check_row = 4  # GUI row 4 = rank 4
                enemy_pawn_idx = 0  # white pawns
                ep_rank_bit = 3  # engine rank index for rank4

            # Check adjacent files for enemy pawn
            can_capture = False
            for dc in [-1, 1]:
                adj = ep_col + dc
                if 0 <= adj <= 7:
                    p = self.squares[check_row][adj].piece
                    if p and p.name == 'pawn':
                        can_capture = True
                        break

            if can_capture:
                ep_file = ep_col

        return bitboards, side, castling, ep_file
    


    def bitboards_to_768(bitboards):
        """
        bitboards: iterable of 12 uint64 values (python int or numpy uint64)
        returns: numpy.float32 array shape (768,)
        mapping: piece_idx*64 + sq (sq 0..63, a1=0 if you use same ordering)
        """
        x = np.zeros(12 * 64, dtype=np.float32)
        for piece_idx, bb in enumerate(bitboards):
            # bb may be python int
            b = int(bb)
            while b:
                lsb = b & -b
                sq = (lsb.bit_length() - 1)  # 0..63
                x[piece_idx * 64 + sq] = 1.0
                b &= b - 1
        return x
    


        


def sq_to_alg(sq):
    FILES = "abcdefgh"
    file = FILES[sq % 8]
    rank = (sq // 8) + 1
    return f"{file}{rank}"

def decode_bitboards(bitboards):
    names = [
        "WP", "WN", "WB", "WR", "WQ", "WK",
        "BP", "BN", "BB", "BR", "BQ", "BK"
    ]
    for i, bb in enumerate(bitboards):
        bits = []
        x = bb
        j = 0
        while x:
            if x & 1:
                bits.append(sq_to_alg(j))
            x >>= 1
            j += 1
        print(f"{names[i]:>3} ({i:2}): {hex(bb)} -> {bits}")

