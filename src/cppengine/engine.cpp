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
// Generate moves (fully safe) with MVV-LVA scores
// -----------------------------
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
#ifdef _MSC_VER
    king_sq = _tzcnt_u64(king_bb);
#else
    king_sq = __builtin_ctzll(king_bb);
#endif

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
    int push_dir = side==0?8:-8;
    int start_rank = side==0?1:6;
    uint64_t temp = pawns;
    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);

        // Single push
        int target_sq = sq+push_dir;
        if(!(all_pieces & (1ULL<<target_sq))){
            bool needs_check = sensitive & (1ULL<<sq) || ((side==0 && r==6)||(side==1 && r==1));
            if(!needs_check) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
            else {
                MoveInfo info = apply_move(Move{sq,target_sq});
                if(!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                undo_move(Move{sq,target_sq}, info);
            }

            // Double push
            if(r==start_rank){
                int double_sq = sq + 2*push_dir;
                if(!(all_pieces & (1ULL<<double_sq))){
                    if(!(sensitive & (1ULL<<sq))) legal.push_back({Move{sq,double_sq}, score_move(sq,double_sq)});
                    else {
                        MoveInfo info = apply_move(Move{sq,double_sq});
                        if(!in_check(side^1)) legal.push_back({Move{sq,double_sq}, score_move(sq,double_sq)});
                        undo_move(Move{sq,double_sq}, info);
                    }
                }
            }
        }

        // Captures (always need check)
        for(int dc=-1;dc<=1;dc+=2){
            int cap_col = c+dc, cap_row = r + (side==0?1:-1);
            if(cap_row>=0 && cap_row<8 && cap_col>=0 && cap_col<8){
                int cap_sq = cap_row*8 + cap_col;
                if(opp_pieces & (1ULL<<cap_sq) || (ep_file!=-1 && cap_row == (side==0?5:2) && cap_col==ep_file)){
                    MoveInfo info = apply_move(Move{sq,cap_sq});
                    if(!in_check(side^1)) legal.push_back({Move{sq,cap_sq}, score_move(sq,cap_sq)});
                    undo_move(Move{sq,cap_sq}, info);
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
                if(!(own_pieces & (1ULL<<target_sq))){
                    if(!(sensitive & (1ULL<<sq))) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                    else {
                        MoveInfo info = apply_move(Move{sq,target_sq});
                        if(!in_check(side^1)) legal.push_back({Move{sq,target_sq}, score_move(sq,target_sq)});
                        undo_move(Move{sq,target_sq}, info);
                    }
                }
            }
        }
    }

    // -----------------------------
    // King moves + castling (always need check)
    // -----------------------------
    const int KING_OFFSETS[8][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};
    temp = king;
    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);
        for(auto &off: KING_OFFSETS){
            int tr = r+off[0], tc = c+off[1];
            if(tr>=0 && tr<8 && tc>=0 && tc<8 && !(own_pieces & (1ULL<<(tr*8+tc)))){
                MoveInfo info = apply_move(Move{sq,tr*8+tc});
                if(!in_check(side^1)) legal.push_back({Move{sq,tr*8+tc}, score_move(sq,tr*8+tc)});
                undo_move(Move{sq,tr*8+tc}, info);
            }
        }
    }

    // Castling moves (always apply + check)
    if(!in_check(side)){
        if(side==0){
            if(castling & 0b0001 && !(all_pieces & ((1ULL<<5)|(1ULL<<6))) &&
               !is_square_attacked(5,1) && !is_square_attacked(6,1))
            {
                MoveInfo info = apply_move(Move{4,6});
                if(!in_check(side^1)) legal.push_back({Move{4,6},0});
                undo_move(Move{4,6}, info);
            }
            if(castling & 0b0010 && !(all_pieces & ((1ULL<<1)|(1ULL<<2)|(1ULL<<3))) &&
               !is_square_attacked(3,1) && !is_square_attacked(2,1))
            {
                MoveInfo info = apply_move(Move{4,2});
                if(!in_check(side^1)) legal.push_back({Move{4,2},0});
                undo_move(Move{4,2}, info);
            }
        } else {
            if(castling & 0b0100 && !(all_pieces & ((1ULL<<61)|(1ULL<<62))) &&
               !is_square_attacked(61,0) && !is_square_attacked(62,0))
            {
                MoveInfo info = apply_move(Move{60,62});
                if(!in_check(side^1)) legal.push_back({Move{60,62},0});
                undo_move(Move{60,62}, info);
            }
            if(castling & 0b1000 && !(all_pieces & ((1ULL<<57)|(1ULL<<58)|(1ULL<<59))) &&
               !is_square_attacked(59,0) && !is_square_attacked(58,0))
            {
                MoveInfo info = apply_move(Move{60,58});
                if(!in_check(side^1)) legal.push_back({Move{60,58},0});
                undo_move(Move{60,58}, info);
            }
        }
    }

    // -----------------------------
    // Sliding pieces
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
        int eval = -negamax(board, depth - 1, -beta, -alpha);
        board.undo_move(m, info);

        if (eval > maxEval) maxEval = eval;
        if (eval > alpha) alpha = eval;
        if (alpha >= beta) break; // beta cutoff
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
