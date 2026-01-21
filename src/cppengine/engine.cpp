#include "engine.h"
#include <array>
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <iostream>
#ifdef _MSC_VER
#include <intrin.h>  // for __popcnt64
#endif

// -----------------------------
// Helpers
// -----------------------------

inline int bit_to_row(int sq) { return sq / 8; }
inline int bit_to_col(int sq) { return sq % 8; }

// pop least significant bit
inline int pop_lsb(uint64_t &bb) {
    uint64_t lsb = bb & -bb;
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward64(&idx, bb);
    bb &= bb - 1;
    return static_cast<int>(idx);
#else
    int idx = __builtin_ctzll(bb);
    bb &= bb - 1;
    return idx;
#endif
}

// -----------------------------
// Board interface
// -----------------------------
void Board::from_python(const std::array<uint64_t,12>& bb, int s, int cast, int ep) {
    bitboards = bb;
    side = s;
    castling = cast;
    ep_file = ep;
}

// -----------------------------
// Apply / undo move
// -----------------------------
Board::MoveInfo Board::apply_move(const Move& m) {
   Board::MoveInfo info;
    info.from_sq = m.from_sq;
    info.to_sq   = m.to_sq;
    info.prev_ep = ep_file;
    info.prev_castling = castling;
    info.promotion = -1;
    info.castling = false;
    info.captured_piece_type = -1;

    // Determine moving piece
    int moving_piece_type = -1;
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.from_sq)) {
            moving_piece_type = i;
            break;
        }
    }

    // Remove from origin
    bitboards[moving_piece_type] &= ~(1ULL << m.from_sq);

    // Handle normal capture
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.to_sq)) {
            info.captured_piece_bb = 1ULL << m.to_sq;
            info.captured_piece_type = i;
            bitboards[i] &= ~(1ULL << m.to_sq);
            break;
        }
    }
      // --- En-passant capture ---
    // Pawn moves diagonally but no normal capture occurred
    if (moving_piece_type % 6 == 0 && info.captured_piece_type == -1 &&
        (m.from_sq % 8 != m.to_sq % 8)) {
        int cap_sq = side == 0 ? m.to_sq - 8 : m.to_sq + 8;  // captured pawn square
        int cap_type = side == 0 ? 6 : 0;                   // captured pawn type
        info.captured_piece_bb = 1ULL << cap_sq;
        info.captured_piece_type = cap_type;
        bitboards[cap_type] &= ~(1ULL << cap_sq);
    }

   if (moving_piece_type % 6 == 0) {
        int rank = m.to_sq / 8;
        if ((side == 0 && rank == 7) || (side == 1 && rank == 0)) {
            moving_piece_type = (side == 0 ? 4 : 10); // promote to queen
            info.promotion = moving_piece_type;
        }
    }
 // Castling
    if (moving_piece_type % 6 == 5 && abs((m.to_sq % 8) - (m.from_sq % 8)) == 2) {
        info.castling = true;
        if (m.to_sq % 8 == 6) { // kingside
            info.rook_from = m.from_sq + 3;
            info.rook_to   = m.from_sq + 1;
        } else { // queenside
            info.rook_from = m.from_sq - 4;
            info.rook_to   = m.from_sq - 1;
        }
        bitboards[(moving_piece_type / 6) * 6 + 3] &= ~(1ULL << info.rook_from);
        bitboards[(moving_piece_type / 6) * 6 + 3] |= 1ULL << info.rook_to;
    }

    // Move piece to destination
    bitboards[moving_piece_type] |= 1ULL << m.to_sq;

    // Set en-passant square for double pawn push
    ep_file = -1;
    if (moving_piece_type % 6 == 0 && abs((m.to_sq / 8) - (m.from_sq / 8)) == 2) {
        ep_file = m.from_sq % 8;
    }

    // Update castling rights
    if (moving_piece_type % 6 == 5) { // king
        if (side == 0) castling &= 0b0011;
        else castling &= 0b1100;
    }
    if (moving_piece_type % 6 == 3) { // rook
        if (m.from_sq == 0) castling &= 0b1110;
        if (m.from_sq == 7) castling &= 0b1101;
        if (m.from_sq == 56) castling &= 0b1011;
        if (m.from_sq == 63) castling &= 0b0111;
    }

    // Flip side
    side ^= 1;
    return info;
}

void Board::undo_move(const Move& m, const Board::MoveInfo& info) {
    // Flip side back
    side ^= 1;

    // Restore castling and ep
    castling = info.prev_castling;
    ep_file = info.prev_ep;

    // Determine moved piece
    int moving_piece_type = -1;
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.to_sq)) {
            moving_piece_type = i;
            break;
        }
    }

    // Remove from destination
    bitboards[moving_piece_type] &= ~(1ULL << m.to_sq);

    // Undo promotion
    if (info.promotion != -1) moving_piece_type = side == 0 ? 0 : 6;

    // Restore piece to origin
    bitboards[moving_piece_type] |= 1ULL << m.from_sq;

    // Restore captured
    if (info.captured_piece_type != -1) {
        bitboards[info.captured_piece_type] |= info.captured_piece_bb;
    }

    // Undo castling rook
    if (info.castling) {
        bitboards[(moving_piece_type / 6) * 6 + 3] &= ~(1ULL << info.rook_to);
        bitboards[(moving_piece_type / 6) * 6 + 3] |= 1ULL << info.rook_from;
    }
}
bool Board::is_square_attacked(int sq, int by_side) const {
    int base = by_side == 0 ? 0 : 6;

    uint64_t attackers;
    uint64_t all = 0;
    for (int i = 0; i < 12; ++i) all |= bitboards[i];

    int r = sq / 8;
    int c = sq % 8;

    // Pawns
    if (by_side == 0) {
        if (r > 0 && c > 0 && (bitboards[0] & (1ULL << (sq - 9)))) return true;
        if (r > 0 && c < 7 && (bitboards[0] & (1ULL << (sq - 7)))) return true;
    } else {
        if (r < 7 && c > 0 && (bitboards[6] & (1ULL << (sq + 7)))) return true;
        if (r < 7 && c < 7 && (bitboards[6] & (1ULL << (sq + 9)))) return true;
    }

    // Knights
    const int KNIGHT_OFFS[8] = {17,15,10,6,-17,-15,-10,-6};
    attackers = bitboards[1 + base];
    for (int d : KNIGHT_OFFS) {
        int t = sq + d;
        if (t >= 0 && t < 64 && (attackers & (1ULL << t)))
            return true;
    }

    // King
    const int KING_OFFS[8] = {1,-1,8,-8,9,7,-9,-7};
    attackers = bitboards[5 + base];
    for (int d : KING_OFFS) {
        int t = sq + d;
        if (t >= 0 && t < 64 && (attackers & (1ULL << t)))
            return true;
    }

    // Sliding pieces
    auto slide_check = [&](int dr, int dc, uint64_t sliders) {
        int rr = r + dr;
        int cc = c + dc;
        while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
            int t = rr * 8 + cc;
            if (all & (1ULL << t)) {
                if (sliders & (1ULL << t)) return true;
                break;
            }
            rr += dr;
            cc += dc;
        }
        return false;
    };

    uint64_t bishops = bitboards[2 + base] | bitboards[4 + base];
    uint64_t rooks   = bitboards[3 + base] | bitboards[4 + base];

    if (slide_check(1,0,rooks)) return true;
    if (slide_check(-1,0,rooks)) return true;
    if (slide_check(0,1,rooks)) return true;
    if (slide_check(0,-1,rooks)) return true;

    if (slide_check(1,1,bishops)) return true;
    if (slide_check(1,-1,bishops)) return true;
    if (slide_check(-1,1,bishops)) return true;
    if (slide_check(-1,-1,bishops)) return true;

    return false;
}

bool Board::in_check(int side_to_check) const {
    uint64_t king_bb = bitboards[5 + (side_to_check == 0 ? 0 : 6)];
    if (!king_bb) return false;

    int king_sq =
#ifdef _MSC_VER
        _tzcnt_u64(king_bb);
#else
        __builtin_ctzll(king_bb);
#endif

    return is_square_attacked(king_sq, side_to_check ^ 1);
}


// -----------------------------
// Generate moves (fully safe)
// -----------------------------
std::vector<Move> Board::generate_moves() {
    std::vector<Move> moves;

    int base = side == 0 ? 0 : 6;
    uint64_t pawns   = bitboards[0 + base];
    uint64_t knights = bitboards[1 + base];
    uint64_t bishops = bitboards[2 + base];
    uint64_t rooks   = bitboards[3 + base];
    uint64_t queens  = bitboards[4 + base];
    uint64_t king    = bitboards[5 + base];

    uint64_t all_pieces = 0;
    for (int i = 0; i < 12; ++i) all_pieces |= bitboards[i];
    uint64_t own_pieces = 0;
    for (int i = base; i < base + 6; ++i) own_pieces |= bitboards[i];
    uint64_t opp_pieces = all_pieces & ~own_pieces;

    // -----------------------------
    // Pawn moves
    // -----------------------------
    uint64_t temp = pawns;
    int push_dir = side == 0 ? 8 : -8;
    int start_rank = side == 0 ? 1 : 6;

    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq);
        int c = bit_to_col(sq);

        // Forward move
        int target_sq = sq + push_dir;
        int target_r = r + (side == 0 ? 1 : -1);
        if (target_r >= 0 && target_r < 8 && !(all_pieces & (1ULL << target_sq))) {
            moves.push_back(Move{sq, target_sq});
            // Double push
            int double_sq = sq + 2*push_dir;
            int double_r = r + (side == 0 ? 2 : -2);
            if (r == start_rank && double_r >= 0 && double_r < 8 && !(all_pieces & (1ULL << double_sq))) {
                moves.push_back(Move{sq, double_sq});
            }
        }

        // Captures
        for (int dc = -1; dc <= 1; dc += 2) { // left (-1) and right (+1)
            int cap_col = c + dc;
            int cap_row = r + (side == 0 ? 1 : -1);
            if (cap_row >= 0 && cap_row < 8 && cap_col >= 0 && cap_col < 8) {
                int cap_sq = cap_row * 8 + cap_col;
                if (opp_pieces & (1ULL << cap_sq)) moves.push_back(Move{sq, cap_sq});
                // En passant
                if (ep_file != -1 && cap_row == (side == 0 ? 5 : 2) && cap_col == ep_file)
                    moves.push_back(Move{sq, cap_sq});
            }
        }
    }

    // -----------------------------
    // Knight moves
    // -----------------------------
    const int KNIGHT_OFFSETS[8][2] = { {-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1} };
    temp = knights;
    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq), c = bit_to_col(sq);
        for (auto &offset : KNIGHT_OFFSETS) {
            int tr = r + offset[0];
            int tc = c + offset[1];
            if (tr >= 0 && tr < 8 && tc >= 0 && tc < 8) {
                int target_sq = tr*8 + tc;
                if (!(own_pieces & (1ULL << target_sq)))
                    moves.push_back(Move{sq, target_sq});
            }
        }
    }

    // -----------------------------
    // King moves
    // -----------------------------
    const int KING_OFFSETS[8][2] = { {-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1} };
    temp = king;
    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq), c = bit_to_col(sq);
        for (auto &offset : KING_OFFSETS) {
            int tr = r + offset[0];
            int tc = c + offset[1];
            if (tr >= 0 && tr < 8 && tc >= 0 && tc < 8) {
                int target_sq = tr*8 + tc;
                if (!(own_pieces & (1ULL << target_sq)))
                    moves.push_back(Move{sq, target_sq});
            }
        }
    }

    // -----------------------------
    // Castling
    // -----------------------------
    if (!in_check(side)) {
        if (side == 0) { // White
            // Kingside
            if (castling & 0b0001 && !(all_pieces & ((1ULL<<5)|(1ULL<<6))) &&
                !is_square_attacked(5,1) && !is_square_attacked(6,1))
                moves.push_back(Move{4,6});
            // Queenside
            if (castling & 0b0010 && !(all_pieces & ((1ULL<<1)|(1ULL<<2)|(1ULL<<3))) &&
                !is_square_attacked(3,1) && !is_square_attacked(2,1))
                moves.push_back(Move{4,2});
        } else { // Black
            if (castling & 0b0100 && !(all_pieces & ((1ULL<<61)|(1ULL<<62))) &&
                !is_square_attacked(61,0) && !is_square_attacked(62,0))
                moves.push_back(Move{60,62});
            if (castling & 0b1000 && !(all_pieces & ((1ULL<<57)|(1ULL<<58)|(1ULL<<59))) &&
                !is_square_attacked(59,0) && !is_square_attacked(58,0))
                moves.push_back(Move{60,58});
        }
    }

    // -----------------------------
    // Sliding pieces
    // -----------------------------
    auto generate_slides = [&](uint64_t bb, const int* directions, int num_dirs) {
        uint64_t t = bb;
        while (t) {
            int sq = pop_lsb(t);
            int r = bit_to_row(sq), c = bit_to_col(sq);
            for (int i = 0; i < num_dirs; ++i) {
                int dr = directions[i*2];
                int dc = directions[i*2+1];
                int rr = r + dr, cc = c + dc;
                while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
                    int target_sq = rr*8 + cc;
                    if (own_pieces & (1ULL << target_sq)) break;
                    moves.push_back(Move{sq, target_sq});
                    if (opp_pieces & (1ULL << target_sq)) break;
                    rr += dr; cc += dc;
                }
            }
        }
    };

    const int ORTH_DIRS[8] = { -1,0, 1,0, 0,-1, 0,1 };
    const int DIAG_DIRS[8] = { -1,-1, -1,1, 1,-1, 1,1 };
    generate_slides(bishops, DIAG_DIRS, 4);
    generate_slides(rooks, ORTH_DIRS, 4);
    generate_slides(queens, ORTH_DIRS, 4);
    generate_slides(queens, DIAG_DIRS, 4);

    // -----------------------------
    // Keep only legal moves (king not left in check)
    // -----------------------------
    std::vector<Move> legal;
    for (auto &m : moves) {
        MoveInfo info = apply_move(m);
        if (!in_check(side ^ 1)) {   // after apply, side has flipped
            legal.push_back(m);
        }
        undo_move(m, info);
    }

    return legal;
}


// -----------------------------
// Evaluate board
// -----------------------------
int Board::evaluate() {
    const int piece_values[12] = {100, 320, 330, 500, 900, 10000,
                                  100, 320, 330, 500, 900, 10000};
    int score = 0;

    for (int i = 0; i < 12; ++i) {
        int bb_count = 0;
#ifdef _MSC_VER
        bb_count = static_cast<int>(__popcnt64(bitboards[i]));
#else
        bb_count = __builtin_popcountll(bitboards[i]);
#endif
        score += bb_count * piece_values[i] * ((i < 6) ? 1 : -1);
    }

    return side == 0 ? score : -score;
}

// -----------------------------
// Simple Negamax with Alpha-Beta
// -----------------------------
int negamax(Board &board, int depth, int alpha, int beta) {
    if (depth == 0) return board.evaluate();

    int maxEval = -1000000;
    auto moves = board.generate_moves();
    for (auto &m : moves) {
        Board::MoveInfo info = board.apply_move(m);
        int eval = -negamax(board, depth - 1, -beta, -alpha);
        board.undo_move(m, info);

        if (eval > maxEval) maxEval = eval;
        if (eval > alpha) alpha = eval;
        if (alpha >= beta) break; // beta cutoff
    }
    return maxEval;
}

Move Board::search(int depth) {
    auto moves = generate_moves();
    if (moves.empty()) return Move{0,0}; // no moves

    Move bestMove = moves[0];
    int bestScore = -1000000;

    for (auto &m : moves) {
        Board::MoveInfo info = apply_move(m);
        int score = -negamax(*this, depth - 1, -1000000, 1000000);
        undo_move(m, info);
        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
        }
    }
    return bestMove;
}
