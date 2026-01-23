#include "engine.h"
#include <array>
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <iomanip> 
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <cstdint>
#include <array>


#ifdef _MSC_VER
#include <intrin.h>  // for __popcnt64
#endif

// -----------------------------
// Helpers
// -----------------------------


// helper - small popcount (portable)
static int popcount64(uint64_t x) {
    int c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
}

static void dump_bitboards(const std::array<uint64_t,12>& bb, std::ostream &o = std::cerr) {
    for (int i = 0; i < 12; ++i) {
        o << " bb[" << std::hex << i << "]=" << bb[i];
    }
    o << std::dec << "\n";
}




inline int bit_to_row(int sq) { return sq / 8; }
inline int bit_to_col(int sq) { return sq % 8; }
constexpr int piece_values[12] = {100, 320, 330, 500, 900, 10000,
                                  100, 320, 330, 500, 900, 10000};

inline int mvv_lva_score(int attacker, int victim) {
    return piece_values[victim] * 10 - piece_values[attacker];
}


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
// Apply move (robust version)
// -----------------------------
Board::MoveInfo Board::apply_move(const Move& m) {
    Board::MoveInfo info{};
    info.from_sq = m.from_sq;
    info.to_sq   = m.to_sq;
    info.prev_ep = ep_file;
    info.prev_castling = castling;
    info.promotion = -1;
    info.castling = false;
    info.captured_piece_type = -1;
    info.captured_piece_bb = 0;
    info.moving_piece_type = -1;

    // Validate squares BEFORE touching board
    if (m.from_sq < 0 || m.from_sq > 63 || m.to_sq < 0 || m.to_sq > 63) {
        std::cerr << "apply_move: invalid square\n";
        std::abort();
    }

    // 1) Find moving piece
    int orig_moving = -1;
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.from_sq)) {
            orig_moving = i;
            break;
        }
    }
    if (orig_moving == -1) {
        std::cerr << "apply_move: no piece at from_sq " << m.from_sq
                  << " side=" << side << "\n";
        std::abort();
    }
    info.moving_piece_type = orig_moving;

    // 2) Remove moving piece
    bitboards[orig_moving] &= ~(1ULL << m.from_sq);

    // 3) Normal capture
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.to_sq)) {
            info.captured_piece_bb = (1ULL << m.to_sq);
            info.captured_piece_type = i;
            bitboards[i] &= ~(1ULL << m.to_sq);
            break;
        }
    }

    // 4) En-passant
    if ((orig_moving % 6 == 0) &&
        info.captured_piece_type == -1 &&
        (m.from_sq % 8 != m.to_sq % 8) &&
        ep_file == (m.to_sq % 8)) {

        int cap_sq = (side == 0) ? (m.to_sq - 8) : (m.to_sq + 8);
        if (cap_sq < 0 || cap_sq > 63) {
            std::cerr << "apply_move: EP square invalid\n";
            std::abort();
        }

        int cap_type = (side == 0) ? 6 : 0;
        info.captured_piece_bb = (1ULL << cap_sq);
        info.captured_piece_type = cap_type;
        bitboards[cap_type] &= ~(1ULL << cap_sq);
    }

    // 5) Promotion
    int final_piece_index = orig_moving;
    if (orig_moving % 6 == 0) {
        int rank = m.to_sq / 8;
        if ((orig_moving < 6 && rank == 7) || (orig_moving >= 6 && rank == 0)) {
            final_piece_index = (orig_moving < 6 ? 4 : 10);
            info.promotion = final_piece_index;
        }
    }

    // 6) Castling rook move only
    int file_diff = (m.to_sq % 8) - (m.from_sq % 8);
    if ((orig_moving % 6 == 5) && std::abs(file_diff) == 2) {
        info.castling = true;

        if ((m.to_sq % 8) == 6) {
            info.rook_from = m.from_sq + 3;
            info.rook_to   = m.from_sq + 1;
        } else {
            info.rook_from = m.from_sq - 4;
            info.rook_to   = m.from_sq - 1;
        }

        int rook_index = ((orig_moving < 6) ? 0 : 6) + 3;
        if (!(bitboards[rook_index] & (1ULL << info.rook_from))) {
            std::cerr << "apply_move: castling rook missing\n";
            std::abort();
        }

        bitboards[rook_index] &= ~(1ULL << info.rook_from);
        bitboards[rook_index] |=  (1ULL << info.rook_to);
    }

    // 7) Place piece
    bitboards[final_piece_index] |= (1ULL << m.to_sq);

    // 8) EP file
    ep_file = -1;
    if ((orig_moving % 6 == 0) &&
        std::abs((m.to_sq / 8) - (m.from_sq / 8)) == 2) {
        ep_file = m.from_sq % 8;
    }

    // 9) Castling rights
    if (orig_moving % 6 == 5) {
        if (orig_moving < 6) castling &= ~3;
        else castling &= ~12;
    }
    if (orig_moving % 6 == 3) {
        if (m.from_sq == 0)  castling &= ~(1<<1);
        if (m.from_sq == 7)  castling &= ~(1<<0);
        if (m.from_sq == 56) castling &= ~(1<<3);
        if (m.from_sq == 63) castling &= ~(1<<2);
    }

    // 10) Flip side
    side ^= 1;

    if (!bitboards[5] || !bitboards[11]) {
        std::cerr << "KING LOST in apply_move\n";
        std::abort();
    }

    return info;
}


// -----------------------------
// Undo move (robust version)
// -----------------------------
void Board::undo_move(const Move& m, const Board::MoveInfo& info) {
    side ^= 1;
    castling = info.prev_castling;
    ep_file = info.prev_ep;

    int orig_moving = info.moving_piece_type;
    if (orig_moving < 0 || orig_moving > 11) {
        std::cerr << "undo_move: invalid moving piece\n";
        std::abort();
    }

    // Remove piece from to_sq
    bool found = false;
    for (int i = 0; i < 12; ++i) {
        if (bitboards[i] & (1ULL << m.to_sq)) {
            bitboards[i] &= ~(1ULL << m.to_sq);
            found = true;
            break;
        }
    }
    if (!found) {
        std::cerr << "undo_move: nothing on to_sq\n";
        std::abort();
    }

    // Restore mover
    if (info.promotion != -1) {
        int pawn_index = (orig_moving < 6) ? 0 : 6;
        bitboards[pawn_index] |= (1ULL << m.from_sq);
    } else {
        bitboards[orig_moving] |= (1ULL << m.from_sq);
    }

    // Restore capture
    if (info.captured_piece_type != -1)
        bitboards[info.captured_piece_type] |= info.captured_piece_bb;

    // Undo rook for castling
    if (info.castling) {
        int rook_index = ((orig_moving < 6) ? 0 : 6) + 3;
        bitboards[rook_index] &= ~(1ULL << info.rook_to);
        bitboards[rook_index] |=  (1ULL << info.rook_from);
    }

    if (!bitboards[5] || !bitboards[11]) {
        std::cerr << "KING LOST in undo_move\n";
        std::abort();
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



std::vector<std::pair<Move,int>> Board::generate_moves_scored() {
    std::vector<std::pair<Move,int>> legal;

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

    // Opponent king bitboard: index 11 if we are white (side==0), else 5
    uint64_t opp_king_bb = (side == 0) ? bitboards[11] : bitboards[5];

    auto score_move = [&](int from_sq, int to_sq) -> int {
        int captured_type = -1, attacker_type = -1;
        for (int i = 0; i < 12; ++i){
            if (bitboards[i] & (1ULL<<to_sq)) captured_type = i;
            if (bitboards[i] & (1ULL<<from_sq)) attacker_type = i;
        }
        return (captured_type != -1 && attacker_type != -1) ? mvv_lva_score(attacker_type, captured_type) : 0;
    };

    // -----------------------------
    // Sensitive squares (could uncover check)
    // -----------------------------
    int king_sq = -1;
    uint64_t king_bb = king;
    if (king_bb) {
#ifdef _MSC_VER
        king_sq = _tzcnt_u64(king_bb);
#else
        king_sq = __builtin_ctzll(king_bb);
#endif
    } else {
        // Shouldn't happen: missing king; return empty list (or abort)
        return legal;
    }

    uint64_t sensitive = 0ULL;
    const int ORTH_DIRS[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    const int DIAG_DIRS[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
    auto add_ray_to_sensitive = [&](int dr,int dc){
        int r = bit_to_row(king_sq), c = bit_to_col(king_sq);
        r+=dr;c+=dc;
        while(r>=0 && r<8 && c>=0 && c<8){
            int sq = r*8 + c;
            if(all_pieces & (1ULL<<sq)){
                sensitive |= (1ULL<<sq);
                break;
            }
            r+=dr;c+=dc;
        }
    };
    for(auto &d: ORTH_DIRS) add_ray_to_sensitive(d[0],d[1]);
    for(auto &d: DIAG_DIRS) add_ray_to_sensitive(d[0],d[1]);

    // -----------------------------
    // Pawn moves
    // -----------------------------
    int push_dir = side==0 ? 8 : -8;
    int start_rank = side==0 ? 1 : 6;
    uint64_t temp = pawns;
    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);

        // Single push
        int target_sq = sq + push_dir;
        if (target_sq >= 0 && target_sq < 64 && !(all_pieces & (1ULL<<target_sq))) {
            bool needs_check = (sensitive & (1ULL<<sq)) || ((side==0 && r==6)||(side==1 && r==1));
            if (!needs_check) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
            else {
                MoveInfo info = apply_move(Move{sq,target_sq});
                if (!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                undo_move(Move{sq,target_sq}, info);
            }

            // Double push
            if(r==start_rank){
                int double_sq = sq + 2*push_dir;
                if (double_sq >=0 && double_sq < 64 && !(all_pieces & (1ULL<<double_sq))) {
                    if(!(sensitive & (1ULL<<sq))) legal.push_back({Move{sq,double_sq}, score_move(sq,double_sq)});
                    else {
                        MoveInfo info = apply_move(Move{sq,double_sq});
                        if(!in_check(side^1)) legal.push_back({Move{sq,double_sq}, score_move(sq,double_sq)});
                        undo_move(Move{sq,double_sq}, info);
                    }
                }
            }
        }

        // Captures (including en-passant)
        for(int dc=-1; dc<=1; dc+=2){
            int cap_col = c+dc, cap_row = r + (side==0 ? 1 : -1);
            if(cap_row>=0 && cap_row<8 && cap_col>=0 && cap_col<8){
                int cap_sq = cap_row*8 + cap_col;
                bool is_capture = (opp_pieces & (1ULL<<cap_sq)) != 0;
                bool is_ep = (ep_file != -1 && cap_col == ep_file && cap_row == (side==0?5:2));
                if (is_capture || is_ep) {
                    // **Skip moves that capture the opponent king**
                    if (opp_king_bb & (1ULL<<cap_sq)) {
                        // skip (illegal/invalid)
                    } else {
                        MoveInfo info = apply_move(Move{sq,cap_sq});
                        if(!in_check(side^1)) legal.push_back({Move{sq,cap_sq}, score_move(sq,cap_sq)});
                        undo_move(Move{sq,cap_sq}, info);
                    }
                }
            }
        }
    }

    // -----------------------------
    // Knight moves
    // -----------------------------
    const int KNIGHT_OFFSETS[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
    temp = knights;
    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);
        for(auto &off: KNIGHT_OFFSETS){
            int tr = r+off[0], tc = c+off[1];
            if(tr>=0 && tr<8 && tc>=0 && tc<8){
                int target_sq = tr*8+tc;
                // skip own pieces
                if(own_pieces & (1ULL<<target_sq)) continue;
                // skip capturing king
                if(opp_king_bb & (1ULL<<target_sq)) continue;

                if(!(sensitive & (1ULL<<sq))) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                else {
                    MoveInfo info = apply_move(Move{sq,target_sq});
                    if(!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                    undo_move(Move{sq,target_sq}, info);
                }
            }
        }
    }

    // -----------------------------
    // King moves (always need check)
    // -----------------------------
    const int KING_OFFSETS[8][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};
    temp = king;
    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);
        for(auto &off: KING_OFFSETS){
            int tr = r+off[0], tc = c+off[1];
            if(tr>=0 && tr<8 && tc>=0 && tc<8){
                int target_sq = tr*8+tc;
                if(!(own_pieces & (1ULL<<target_sq))) {
                    // don't allow king to move onto opponent king (shouldn't occur but safe)
                    if(opp_king_bb & (1ULL<<target_sq)) continue;

                    MoveInfo info = apply_move(Move{sq,target_sq});
                    if(!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                    undo_move(Move{sq,target_sq}, info);
                }
            }
        }
    }

   // Castling moves (always apply + check) — SAFER: ensure king/rook exist before attempting
if (!in_check(side)) {
    int king_base_index = base + 5; // index of our king bitboard
    // get the single king square we computed earlier (king_sq)
    // Ensure king_sq is the canonical home square before offering castle moves:
    if (side == 0) {
        // white: king home should be e1 (sq 4) to castle
        const int white_king_home = 4;
        if ((bitboards[king_base_index] & (1ULL << white_king_home)) != 0) {
            // kingside
            if ((castling & 0b0001) &&
                !(all_pieces & ((1ULL<<5) | (1ULL<<6)))) {
                // ensure rook exists at h1
                if (bitboards[base + 3] & (1ULL << 7)) {
                    MoveInfo info = apply_move(Move{white_king_home, 6});
                    if (!in_check(side^1)) legal.push_back({Move{white_king_home,6}, 0});
                    undo_move(Move{white_king_home,6}, info);
                }
            }
            // queenside
            if ((castling & 0b0010) &&
                !(all_pieces & ((1ULL<<1) | (1ULL<<2) | (1ULL<<3)))) {
                // ensure rook exists at a1
                if (bitboards[base + 3] & (1ULL << 0)) {
                    MoveInfo info = apply_move(Move{white_king_home, 2});
                    if (!in_check(side^1)) legal.push_back({Move{white_king_home,2}, 0});
                    undo_move(Move{white_king_home,2}, info);
                }
            }
        } // end if king at home
    } else {
        // black: king home should be e8 (sq 60)
        const int black_king_home = 60;
        if ((bitboards[king_base_index] & (1ULL << black_king_home)) != 0) {
            // kingside
            if ((castling & 0b0100) &&
                !(all_pieces & ((1ULL<<61) | (1ULL<<62)))) {
                // ensure rook exists at h8
                if (bitboards[base + 3] & (1ULL << 63)) {
                    MoveInfo info = apply_move(Move{black_king_home, 62});
                    if (!in_check(side^1)) legal.push_back({Move{black_king_home,62}, 0});
                    undo_move(Move{black_king_home,62}, info);
                }
            }
            // queenside
            if ((castling & 0b1000) &&
                !(all_pieces & ((1ULL<<57) | (1ULL<<58) | (1ULL<<59)))) {
                // ensure rook exists at a8
                if (bitboards[base + 3] & (1ULL << 56)) {
                    MoveInfo info = apply_move(Move{black_king_home, 58});
                    if (!in_check(side^1)) legal.push_back({Move{black_king_home,58}, 0});
                    undo_move(Move{black_king_home,58}, info);
                }
            }
        } // end if king at home
    }
}


    // -----------------------------
    // Sliding pieces (bishops, rooks, queens)
    // -----------------------------
    auto generate_slides = [&](uint64_t bb,const int* dirs,int num_dirs){
        uint64_t t=bb;
        while(t){
            int sq = pop_lsb(t), r=bit_to_row(sq), c=bit_to_col(sq);
            for(int i=0;i<num_dirs;i++){
                int dr=dirs[i*2], dc=dirs[i*2+1];
                int rr=r+dr, cc=c+dc;
                while(rr>=0 && rr<8 && cc>=0 && cc<8){
                    int target_sq = rr*8+cc;
                    if(own_pieces & (1ULL<<target_sq)) break;
                    // if target is opponent king skip
                    if(opp_king_bb & (1ULL<<target_sq)) break;

                    if(!(sensitive & (1ULL<<sq))) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                    else {
                        MoveInfo info = apply_move(Move{sq,target_sq});
                        if(!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                        undo_move(Move{sq,target_sq}, info);
                    }
                    if(opp_pieces & (1ULL<<target_sq)) break;
                    rr+=dr; cc+=dc;
                }
            }
        }
    };

    const int DIAG_DIRS_SLIDES[8] = {-1,-1,-1,1,1,-1,1,1};
    const int ORTH_DIRS_SLIDES[8] = {-1,0,1,0,0,-1,0,1};

    generate_slides(bishops, DIAG_DIRS_SLIDES,4);
    generate_slides(rooks, ORTH_DIRS_SLIDES,4);
    generate_slides(queens,ORTH_DIRS_SLIDES,4);
    generate_slides(queens,DIAG_DIRS_SLIDES,4);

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
// Quiescence search with delta pruning
// -----------------------------
int quiescence(Board &board, int alpha, int beta) {
    int stand_pat = board.evaluate();

    // Delta pruning: only allow a small margin for negative captures
    constexpr int DELTA_MARGIN = 100; // pawn value, tweak if needed

    if (stand_pat + DELTA_MARGIN < alpha)
        return alpha;

    if (stand_pat >= beta)
        return beta;
    if (alpha < stand_pat)
        alpha = stand_pat;

    // Generate all moves
    auto moves_scored = board.generate_moves_scored();

    for (auto &m_pair : moves_scored) {
        Move &m = m_pair.first;
        Board::MoveInfo info = board.apply_move(m);

        bool is_capture_or_promo = info.captured_piece_type != -1 || info.promotion != -1;
        if (is_capture_or_promo) {
            int score = -quiescence(board, -beta, -alpha);
            board.undo_move(m, info);

            if (score >= beta)
                return beta;
            if (score > alpha)
                alpha = score;
        } else {
            board.undo_move(m, info);
        }
    }

    return alpha;
}

// -----------------------------
// Negamax with quiescence at leaf nodes
// -----------------------------
int negamax(Board &board, int depth, int alpha, int beta) {
    if (depth == 0)
        return quiescence(board, alpha, beta);

    int maxEval = -1000000;

    auto moves_scored = board.generate_moves_scored();

    // Sort moves by descending MVV-LVA score
    std::sort(moves_scored.begin(), moves_scored.end(),
              [](const std::pair<Move,int> &a, const std::pair<Move,int> &b) {
                  return a.second > b.second;
              });

    for (auto &m_pair : moves_scored) {
    Move &m = m_pair.first;
    Board::MoveInfo info = board.apply_move(m);

    int eval;
    try {
        eval = -negamax(board, depth - 1, -beta, -alpha);
    } catch (...) {
        board.undo_move(m, info);
        throw;
    }

    board.undo_move(m, info);

    if (eval > maxEval) maxEval = eval;
    if (eval > alpha) alpha = eval;
    if (alpha >= beta) break;
}


    return maxEval;
}

// -----------------------------
// Search with quiescence integrated
// -----------------------------
Move Board::search(int depth) {
    auto moves = generate_moves_scored();
    if (moves.empty()) return Move{0,0};

    Move bestMove = moves[0].first;
    int bestScore = -1000000;

    for (auto &m : moves) {
        Board::MoveInfo info = apply_move(m.first);
        int score = -negamax(*this, depth - 1, -1000000, 1000000);
        undo_move(m.first, info);

        if (score > bestScore) {
            bestScore = score;
            bestMove = m.first;
        }
    }
    return bestMove;
}

Move Board::search_iterative(int max_depth) {
    Move bestMove = {0, 0};
    int bestScore = -1000000;

    for (int depth = 1; depth <= max_depth; ++depth) {
        auto moves = generate_moves_scored();
        if (moves.empty()) break;

        Move currentBest = moves[0].first;
        int currentBestScore = -1000000;

        for (auto &m : moves) {
            Board::MoveInfo info = apply_move(m.first);
            int score = -negamax(*this, depth - 1, -1000000, 1000000);
            undo_move(m.first, info);

            if (score > currentBestScore) {
                currentBestScore = score;
                currentBest = m.first;
            }
        }

        bestMove = currentBest;
        bestScore = currentBestScore;
    }

    return bestMove;
}
