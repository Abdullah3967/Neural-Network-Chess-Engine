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
#include <onnxruntime_cxx_api.h>

#include <vector>
#include <memory>  
#include "polyglot_keys.h"
#include <fstream>
#include <random>
#include <chrono>
#include <atomic>


#define TB_NO_THREADS    
#define TB_NO_HW_POP   
inline int pop_lsb(uint64_t &bb);


#ifdef _MSC_VER
#include <intrin.h>  // for __popcnt64
#endif

// -----------------------------
// Helpers
// -----------------------------
// -----------------------------
static std::string sq_to_str(int sq) {
    char file = 'a' + (sq % 8);
    char rank = '1' + (sq / 8);
    return std::string() + file + rank;
}
static bool move_in_list(const Move& m, const std::vector<std::pair<Move,int>>& moves) {
    for (const auto& mp : moves) {
        if (mp.first.from_sq == m.from_sq && mp.first.to_sq == m.to_sq) {
            return true;
        }
    }
    return false;
}

static std::vector<uint64_t> game_history;

static void print_move_list_debug(const char* label,
                                  const std::vector<std::pair<Move,int>>& moves) {
    std::cout << label;
    for (const auto& mp : moves) {
        std::cout << " " << mp.first.from_sq << "->" << mp.first.to_sq;
    }
    std::cout << "\n";
}

static bool check_board_integrity(const Board& b, const char* context) {
    uint64_t seen = 0ULL;
    bool ok = true;
    for (int i = 0; i < 12; ++i) {
        uint64_t overlap = seen & b.bitboards[i];
        if (overlap) {
            ok = false;
            while (overlap) {
                int sq = pop_lsb(overlap);
                std::cout << "BITBOARD OVERLAP: context=" << context
                          << " sq=" << sq
                          << " piece_index=" << i
                          << " side=" << b.side << "\n";
            }
        }
        seen |= b.bitboards[i];
    }
    return ok;
}
// game_history declared above
// ── Transposition Table ───────────────────────────────────────────────────────
enum TTFlag { TT_EXACT = 0, TT_LOWER = 1, TT_UPPER = 2 };
static uint8_t tt_generation = 0;

struct TTEntry {
    uint64_t hash  = 0;      // 8 bytes
    int      score = 0;      // 4 bytes
    int16_t  depth = 0;      // 2 bytes
    uint8_t  flag  = 0;      // 1 byte
    uint8_t  from  = 0;      // 1 byte  ← split Move into two bytes
    uint8_t  to    = 0;      // 1 byte
     uint8_t  generation = 0;    
};
// Total: 16 bytes exactly
static constexpr int TT_SIZE = 1 << 18;
static TTEntry tt[TT_SIZE];

// ── Zobrist keys ──────────────────────────────────────────────────────────────
static uint64_t ZOBRIST_PIECE[12][64];
static uint64_t ZOBRIST_SIDE;
static uint64_t ZOBRIST_CASTLING[16];
static uint64_t ZOBRIST_EP[8];
static bool zobrist_initialized = false;

void init_zobrist() {
    if (zobrist_initialized) return;
    std::mt19937_64 zrng(0xdeadbeefcafe1234ULL); 
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++)
            ZOBRIST_PIECE[p][s] = zrng();
    ZOBRIST_SIDE = zrng();
    for (int i = 0; i < 16; i++) ZOBRIST_CASTLING[i] = zrng();
    for (int i = 0; i < 8;  i++) ZOBRIST_EP[i]       = zrng();
    zobrist_initialized = true;
}

uint64_t compute_hash(const Board& b) {
    uint64_t h = 0;
    for (int p = 0; p < 12; p++) {
        uint64_t bb = b.bitboards[p];
        while (bb) {
            int sq = pop_lsb(bb);
            h ^= ZOBRIST_PIECE[p][sq];
        }
    }
    if (b.side == 1) h ^= ZOBRIST_SIDE;
    h ^= ZOBRIST_CASTLING[b.castling & 0xF];
    if (b.ep_file >= 0) h ^= ZOBRIST_EP[b.ep_file];
    return h;
}



// // ── Search statistics ─────────────────────────────────────────────────────────
// struct SearchStats {
//     int nodes       = 0;  // total nodes visited in negamax
//     int qnodes      = 0;  // quiescence nodes
//     int beta_cuts   = 0;  // beta cutoffs (pruning)
//     int tb_hits     = 0;  // TB probe hits (leaf)
//     int tb_root_hit = 0;  // TB root probe success
//     int nn_calls    = 0;  // ONNX eval calls
//     int tt_hits     = 0; //transposition table
//     void reset() { nodes=qnodes=beta_cuts=tb_hits=tb_root_hit=nn_calls=0; }
//     void print(double ms) const {
//         int total = nodes + qnodes;
//         std::cout << "=== SEARCH STATS ===\n"
//                   << "  negamax nodes : " << nodes    << "\n"
//                   << "  quiescence    : " << qnodes   << "\n"
//                   << "  total nodes   : " << total    << "\n"
//                   << "  beta cutoffs  : " << beta_cuts << "\n"
//                   << "   TT hits       : " << tt_hits   << "\n"
//                   << "  TB leaf hits  : " << tb_hits  << "\n"
//                   << "  TB root hit   : " << tb_root_hit << "\n"
//                   << "  NN eval calls : " << nn_calls << "\n"
//                   << "  time (ms)     : " << ms       << "\n"
//                   << "  knodes/sec    : " << (total / std::max(ms,1.0) * 1000.0 / 1000.0) << "\n"
//                   << "====================\n";
//     }
// };
// static SearchStats g_stats;

// struct OnnxStats {
//     uint64_t calls = 0;
//     double prep_ms = 0.0;
//     double run_ms  = 0.0;

//     void reset() {
//         calls = 0;
//         prep_ms = 0.0;
//         run_ms = 0.0;
//     }

//     void print() const {
//         std::cout << "=== ONNX STATS ===\n";
//         std::cout << "  eval calls     : " << calls << "\n";
//         std::cout << "  prep time (ms) : " << prep_ms << "\n";
//         std::cout << "  run time (ms)  : " << run_ms << "\n";
//         std::cout << "  total nn ms    : " << (prep_ms + run_ms) << "\n";
//         if (calls > 0) {
//             std::cout << "  avg prep (us)  : " << (prep_ms * 1000.0 / calls) << "\n";
//             std::cout << "  avg run  (us)  : " << (run_ms * 1000.0 / calls) << "\n";
//             std::cout << "  avg total(us)  : " << ((prep_ms + run_ms) * 1000.0 / calls) << "\n";
//         }
//     }
// };

// static OnnxStats g_onnx_stats;

// -----------------------------
// Lazy ONNX runtime accessors
// -----------------------------
static Ort::Env& get_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ChessNN");
    return env;
}

static std::mt19937_64 rng(std::random_device{}());
inline int bit_to_row(int sq);
inline int bit_to_col(int sq);

static Ort::SessionOptions& get_session_options() {
    static Ort::SessionOptions session_options = [] {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return opts;
    }();
    return session_options;
}

static Ort::Session& get_session() {
    static std::unique_ptr<Ort::Session> session;

    if (!session) {
        session = std::make_unique<Ort::Session>(
            get_env(),
            L"C:\\Users\\Moham\\Downloads\\Chess AI\\src\\cppengine\\eval.onnx",
            get_session_options()
        );
    }

    return *session;
}

static Ort::MemoryInfo& get_memory_info() {
    static Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return memory_info;
}

static Ort::RunOptions& get_run_options() {
    static Ort::RunOptions run_options{nullptr};
    return run_options;
}

static bool use_experimental_search() {
    static bool enabled = []() {
        const char* env_flag = std::getenv("CHESS_EXPERIMENTAL_SEARCH");
        return env_flag && env_flag[0] == '1';
    }();
    return enabled;
}

static thread_local int g_experimental_search_override = -1;
static int g_history_heuristic[2][64][64] = {};
static thread_local Move g_killer_moves[128][2] = {};

static bool experimental_search_enabled() {
    if (g_experimental_search_override != -1) {
        return g_experimental_search_override == 1;
    }
    return use_experimental_search();
}

static void decay_history_heuristic() {
    for (int s = 0; s < 2; ++s) {
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                g_history_heuristic[s][from][to] /= 2;
            }
        }
    }
}

static void clear_killer_moves() {
    for (int ply = 0; ply < 128; ++ply) {
        g_killer_moves[ply][0] = Move{0, 0};
        g_killer_moves[ply][1] = Move{0, 0};
    }
}

static bool same_move(const Move& a, const Move& b) {
    return a.from_sq == b.from_sq &&
           a.to_sq == b.to_sq &&
           a.promotion == b.promotion;
}

static int piece_type_on_square(const Board& board, int sq) {
    uint64_t mask = 1ULL << sq;
    for (int i = 0; i < 12; ++i) {
        if (board.bitboards[i] & mask) return i;
    }
    return -1;
}

static bool is_en_passant_move(const Board& board, const Move& m) {
    int mover = piece_type_on_square(board, m.from_sq);
    if (mover != (board.side == 0 ? 0 : 6)) return false;
    if (piece_type_on_square(board, m.to_sq) != -1) return false;
    int from_file = bit_to_col(m.from_sq);
    int to_file = bit_to_col(m.to_sq);
    int to_rank = bit_to_row(m.to_sq);
    return std::abs(from_file - to_file) == 1 &&
           board.ep_file == to_file &&
           to_rank == (board.side == 0 ? 5 : 2);
}

static bool is_quiet_move(const Board& board, const Move& m) {
    if (m.promotion != 0) return false;
    if (piece_type_on_square(board, m.to_sq) != -1) return false;
    if (is_en_passant_move(board, m)) return false;
    return true;
}

static void store_killer_move(int ply, const Move& m) {
    if (ply < 0 || ply >= 128) return;
    if (same_move(g_killer_moves[ply][0], m)) return;
    g_killer_moves[ply][1] = g_killer_moves[ply][0];
    g_killer_moves[ply][0] = m;
}

static int select_best_remaining(std::vector<std::pair<Move,int>>& moves, int start_idx) {
    int best_idx = start_idx;
    for (int i = start_idx + 1; i < static_cast<int>(moves.size()); ++i) {
        if (moves[i].second > moves[best_idx].second) {
            best_idx = i;
        }
    }
    if (best_idx != start_idx) {
        std::swap(moves[start_idx], moves[best_idx]);
    }
    return start_idx;
}

static void apply_experimental_ordering(Board& board,
                                        std::vector<std::pair<Move,int>>& moves,
                                        const Move& tt_move,
                                        int ply,
                                        bool root = false) {
    for (auto& mp : moves) {
        Move& m = mp.first;
        if (tt_move.from_sq != tt_move.to_sq && same_move(m, tt_move)) {
            mp.second += 1000000;
            continue;
        }

        if (!is_quiet_move(board, m)) {
            if (m.promotion != 0) mp.second += 2500;
            continue;
        }

        mp.second += g_history_heuristic[board.side][m.from_sq][m.to_sq];

        if (ply >= 0 && ply < 128) {
            if (same_move(m, g_killer_moves[ply][0])) {
                mp.second += 9000;
            } else if (same_move(m, g_killer_moves[ply][1])) {
                mp.second += 8000;
            }
        }

        if (root) {
            mp.second += 32;
        }
    }
}

std::vector<PolyBookEntry> poly_book;

uint64_t byteswap64(uint64_t x) {
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) <<  8) |
           ((x & 0x000000FF00000000ULL) >>  8) |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
}

uint16_t byteswap16(uint16_t x) { return (x >> 8) | (x << 8); }

std::vector<PolyBookEntry> load_polyglot_book(const std::string& path) {
    std::vector<PolyBookEntry> book;
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cout << "Failed to open book: " << path << "\n"; return book; }
    PolyBookEntry entry;
    while (file.read(reinterpret_cast<char*>(&entry), sizeof(entry))) {
        entry.key    = byteswap64(entry.key);
        entry.move   = byteswap16(entry.move);
        entry.weight = byteswap16(entry.weight);
        book.push_back(entry);
    }
    std::sort(book.begin(), book.end(),
              [](const PolyBookEntry& a, const PolyBookEntry& b){ return a.key < b.key; });
    return book;
}

std::pair<size_t,size_t> find_key_range(const std::vector<PolyBookEntry>& book, uint64_t key) {
    size_t left = 0, right = book.size();
    while (left < right) {
        size_t mid = (left + right) / 2;
        if (book[mid].key < key) left = mid + 1; else right = mid;
    }
    size_t start = left;
    while (left < book.size() && book[left].key == key) left++;
    return { start, left };
}
uint64_t compute_polyglot_key(
    const std::array<uint64_t,12>& bitboards,
    int side, int castling, int ep_file)
{
    uint64_t key = 0ULL;
    for (int engine_piece = 0; engine_piece < 12; ++engine_piece) {
        uint64_t bb = bitboards[engine_piece];
        while (bb) {
#ifdef _MSC_VER
            unsigned long sq; _BitScanForward64(&sq, bb);
#else
            int sq = __builtin_ctzll(bb);
#endif
            bb &= bb - 1;
            int color_bit  = (engine_piece < 6) ? 1 : 0;  // white=1, black=0
            int rank       = sq / 8;
            int file       = sq % 8;
            int poly_sq    = rank * 8 + file;
            int poly_piece = (engine_piece % 6) * 2 + color_bit;
            key ^= Random64[poly_piece * 64 + poly_sq];
        }
    }
    if (castling & 1) key ^= Random64[768];
    if (castling & 2) key ^= Random64[769];
    if (castling & 4) key ^= Random64[770];
    if (castling & 8) key ^= Random64[771];
    if (ep_file >= 0 && ep_file <= 7) key ^= Random64[772 + ep_file];
    if (side == 0) key ^= Random64[780];
    return key;
}

// ── Syzygy tablebase probe ────────────────────────────────────────────────────
static int probe_wdl(const Board& board) {
    uint64_t white   = board.bitboards[0] | board.bitboards[1] | board.bitboards[2]
                     | board.bitboards[3] | board.bitboards[4] | board.bitboards[5];
    uint64_t black   = board.bitboards[6] | board.bitboards[7] | board.bitboards[8]
                     | board.bitboards[9] | board.bitboards[10]| board.bitboards[11];
    uint64_t kings   = board.bitboards[5] | board.bitboards[11];
    uint64_t queens  = board.bitboards[4] | board.bitboards[10];
    uint64_t rooks   = board.bitboards[3] | board.bitboards[9];
    uint64_t bishops = board.bitboards[2] | board.bitboards[8];
    uint64_t knights = board.bitboards[1] | board.bitboards[7];
    uint64_t pawns   = board.bitboards[0] | board.bitboards[6];

    int ep_sq = 0;
    if (board.ep_file >= 0) {
        ep_sq = (board.side == 0) ? (5 * 8 + board.ep_file)
                                  : (2 * 8 + board.ep_file);
    }

    unsigned result = tb_probe_wdl(
        white, black,
        kings, queens, rooks, bishops, knights, pawns,
        ep_sq,
        board.side == 0
    );

   if (result == TB_RESULT_FAILED) return -99;

    switch (TB_GET_WDL(result)) {
        case 4: return  2;  // win
        case 3: return  1;  // cursed win
        case 2: return  0;  // draw
        case 1: return -1;  // blessed loss
        case 0: return -2;  // loss
        default: return 0;
    }
}


static int wdl_to_score(int wdl, int depth) {
    // Use depth so negamax prefers faster wins and delays losses.
    // depth here is the remaining depth — higher remaining depth means
    // we found this result closer to the root (shallower in tree = faster).
    // We add depth so a win found at depth=3 scores higher than depth=1.
    switch (wdl) {
        case  2: return  90000 + depth;  // win:  prefer sooner  (+depth)
        case  1: return   1000 + depth;  // cursed win
        case -1: return  -1000 - depth;  // blessed loss
        case -2: return -90000 - depth;  // loss: prefer later   (-depth)
        default: return  0;
    }
}




// Piece-Square Tables (PSTs) for 12 pieces
// White pieces: normal orientation
// Black pieces: mirrored in evaluation
// -----------------------------

// White Pawns
static constexpr int PST_PAWN[64] = {
      0,  0,  0,  0,  0,  0,  0,  0,
     50, 50, 50, 50, 50, 50, 50, 50,
     10, 10, 20, 30, 30, 20, 10, 10,
      5,  5, 15, 35, 35, 15,  5,  5,
      0,  0, 10, 30, 30, 10,  0,  0,
      5, -5,-10,  0,  0,-10, -5,  5,
      5, 10, 10,-20,-20, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0
};


// White Knights
static constexpr int PST_KNIGHT[64] = {
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
};

// White Bishops
static constexpr int PST_BISHOP[64] = {
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20
};

// White Rooks
static constexpr int PST_ROOK[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0
};

// White Queen
static constexpr int PST_QUEEN[64] = {
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20
};

// White King (middle game)
static constexpr int PST_KING[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20
};

// PST_TABLES for all 12 pieces
static const int* PST_TABLES[12] = {
    PST_PAWN,    // White Pawn
    PST_KNIGHT,  // White Knight
    PST_BISHOP,  // White Bishop
    PST_ROOK,    // White Rook
    PST_QUEEN,   // White Queen
    PST_KING,    // White King
    PST_PAWN,    // Black Pawn
    PST_KNIGHT,  // Black Knight
    PST_BISHOP,  // Black Bishop
    PST_ROOK,    // Black Rook
    PST_QUEEN,   // Black Queen
    PST_KING     // Black King
};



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
    if ((side == 0 && orig_moving >= 6) || (side == 1 && orig_moving < 6)) {
        std::cerr << "apply_move: piece on from_sq does not belong to side. from="
                  << m.from_sq << " piece_index=" << orig_moving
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
    ep_file >= 0 &&                              // ← ep must be set
    ep_file == (m.to_sq % 8) &&
    ((side == 0 && m.to_sq / 8 == 5) ||          // ← white to rank 5
     (side == 1 && m.to_sq / 8 == 2))) {          // ← black to rank 2

    int cap_sq = (side == 0) ? (m.to_sq - 8) : (m.to_sq + 8);
    if (cap_sq < 0 || cap_sq > 63) {
        std::cerr << "apply_move: EP square invalid\n";
        std::abort();
    }

    int cap_type = (side == 0) ? 6 : 0;
    info.captured_piece_bb  = (1ULL << cap_sq);
    info.captured_piece_type = cap_type;
    bitboards[cap_type] &= ~(1ULL << cap_sq);
}

    // 5) Promotion
    int final_piece_index = orig_moving;
    if (orig_moving % 6 == 0) {
        int rank = m.to_sq / 8;
        if ((orig_moving < 6 && rank == 7) || (orig_moving >= 6 && rank == 0)) {
            int promo_offset = (orig_moving < 6 ? 0 : 6);
            switch (m.promotion) {
                case PYRRHIC_FLAG_RPROMO: final_piece_index = 3 + promo_offset; break;
                case PYRRHIC_FLAG_BPROMO: final_piece_index = 2 + promo_offset; break;
                case PYRRHIC_FLAG_NPROMO: final_piece_index = 1 + promo_offset; break;
                case PYRRHIC_FLAG_QPROMO:
                default:
                    final_piece_index = 4 + promo_offset;
                    break;
            }
            info.promotion = final_piece_index;
        }
    }

   // 6) Castling (king move only)
int file_diff = (m.to_sq % 8) - (m.from_sq % 8);
bool king_side_castle = (orig_moving % 6 == 5 && file_diff == 2);
bool queen_side_castle = (orig_moving % 6 == 5 && file_diff == -2);

if (king_side_castle || queen_side_castle) {
    int rook_index = (orig_moving < 6 ? 3 : 9); // white=3, black=9
    int rook_from, rook_to;

    if (king_side_castle) {
        rook_from = m.from_sq + 3;
        rook_to   = m.from_sq + 1;
    } else {
        rook_from = m.from_sq - 4;
        rook_to   = m.from_sq - 1;
    }

    // Move rook only if it exists
    if (bitboards[rook_index] & (1ULL << rook_from)) {
        bitboards[rook_index] &= ~(1ULL << rook_from);
        bitboards[rook_index] |=  (1ULL << rook_to);
        info.castling = true;
        info.rook_from = rook_from;
        info.rook_to   = rook_to;
    }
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
    if (info.captured_piece_type == 3) {
        if (m.to_sq == 0) castling &= ~(1<<1);
        if (m.to_sq == 7) castling &= ~(1<<0);
    }
    if (info.captured_piece_type == 9) {
        if (m.to_sq == 56) castling &= ~(1<<3);
        if (m.to_sq == 63) castling &= ~(1<<2);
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
    int piece_on_to_sq = (info.promotion != -1) ? info.promotion : orig_moving;
    if (!(bitboards[piece_on_to_sq] & (1ULL << m.to_sq))) {
        std::cerr << "undo_move: expected moved piece missing on to_sq. to="
                  << m.to_sq << " expected_piece_index=" << piece_on_to_sq
                  << " side=" << side << "\n";
        std::abort();
    }
    bitboards[piece_on_to_sq] &= ~(1ULL << m.to_sq);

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
    check_board_integrity(*this, "undo_move");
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
    
const int KNIGHT_MOVES[8][2] = {
    {-2,-1},{-2,1},{-1,-2},{-1,2},
    {1,-2},{1,2},{2,-1},{2,1}
};
attackers = bitboards[1 + base];
for (auto& km : KNIGHT_MOVES) {
    int tr = r + km[0];
    int tc = c + km[1];
    if (tr >= 0 && tr < 8 && tc >= 0 && tc < 8) {
        int t = tr * 8 + tc;
        if (attackers & (1ULL << t)) return true;
    }
}
    // King
   // King
const int KING_MOVES[8][2] = {
    {-1,-1},{-1,0},{-1,1},
    {0,-1},        {0,1},
    {1,-1},{1,0},{1,1}
};
attackers = bitboards[5 + base];
for (auto& km : KING_MOVES) {
    int tr = r + km[0];
    int tc = c + km[1];
    if (tr >= 0 && tr < 8 && tc >= 0 && tc < 8) {
        int t = tr * 8 + tc;
        if (attackers & (1ULL << t)) return true;
    }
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
    check_board_integrity(*this, "generate_moves_scored");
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

    uint64_t opp_king_bb = (side == 0) ? bitboards[11] : bitboards[5];
    bool king_in_check = in_check(side);

    auto score_move = [&](int from_sq, int to_sq) -> int {
        int captured_type = -1, attacker_type = -1;
        for (int i = 0; i < 12; ++i){
            if (bitboards[i] & (1ULL<<to_sq)) captured_type = i;
            if (bitboards[i] & (1ULL<<from_sq)) attacker_type = i;
        }
        return (captured_type != -1 && attacker_type != -1)
            ? mvv_lva_score(attacker_type, captured_type) : 0;
    };

   int king_sq;
#ifdef _MSC_VER
    _BitScanForward64((unsigned long*)&king_sq, king);
#else
    king_sq = __builtin_ctzll(king);
#endif

    uint64_t sensitive = 0ULL;

    const int ORTH_DIRS[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    const int DIAG_DIRS[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};

    auto add_ray = [&](int dr,int dc){
        int r = bit_to_row(king_sq), c = bit_to_col(king_sq);
        r+=dr; c+=dc;
        while(r>=0 && r<8 && c>=0 && c<8){
            int sq = r*8+c;
            if(all_pieces & (1ULL<<sq)){ sensitive |= (1ULL<<sq); break; }
            r+=dr; c+=dc;
        }
    };
    for(auto &d:ORTH_DIRS) add_ray(d[0],d[1]);
    for(auto &d:DIAG_DIRS) add_ray(d[0],d[1]);

    auto try_move = [&](int from,int to){
        if (!king_in_check && !(sensitive & (1ULL<<from))) {
            legal.push_back({Move{from,to}, score_move(from,to)});
        } else {
            MoveInfo info = apply_move(Move{from,to});
            if (!in_check(side^1))
                legal.push_back({Move{from,to}, score_move(from,to)});
            undo_move(Move{from,to}, info);
        }
    };

    // Pawns
    int push_dir = side==0 ? 8 : -8;
    int start_rank = side==0 ? 1 : 6;
    uint64_t temp = pawns;

    while(temp){
        int sq = pop_lsb(temp), r = bit_to_row(sq), c = bit_to_col(sq);

        int fwd = sq + push_dir;
        if(fwd>=0 && fwd<64 && !(all_pieces & (1ULL<<fwd))){
            try_move(sq,fwd);
            if(r==start_rank){
                int dbl = sq + 2*push_dir;
                if(!(all_pieces & (1ULL<<dbl)))
                    try_move(sq,dbl);
            }
        }

        for(int dc=-1; dc<=1; dc+=2){
            int tr=r+(side==0?1:-1), tc=c+dc;
            if(tr>=0&&tr<8&&tc>=0&&tc<8){
                int cap=tr*8+tc;
                if((opp_pieces&(1ULL<<cap)) || (ep_file==tc && tr==(side==0?5:2))){
                    if(!(opp_king_bb&(1ULL<<cap)))
                        try_move(sq,cap);
                }
            }
        }
    }

    // Knights
    const int KN[8][2]={{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
    temp = knights;
    while(temp){
        int sq=pop_lsb(temp), r=bit_to_row(sq), c=bit_to_col(sq);
        for(auto&o:KN){
            int tr=r+o[0], tc=c+o[1];
            if(tr>=0&&tr<8&&tc>=0&&tc<8){
                int to=tr*8+tc;
                if(!(own_pieces&(1ULL<<to)) && !(opp_king_bb&(1ULL<<to)))
                    try_move(sq,to);
            }
        }
    }

   
// King normal moves
// =============================
const int KDIR[8][2] = {
    {-1,-1},{-1,0},{-1,1},
    {0,-1},        {0,1},
    {1,-1},{1,0},{1,1}
};

temp = king;

while (temp) {
    int sq = pop_lsb(temp);
    int r = bit_to_row(sq);
    int c = bit_to_col(sq);

    for (auto &o : KDIR) {
        int tr = r + o[0];
        int tc = c + o[1];

        if (tr >= 0 && tr < 8 && tc >= 0 && tc < 8) {
            int to = tr * 8 + tc;

            // Can't capture own piece or move next to enemy king
            if (!(own_pieces & (1ULL << to)) && !(opp_king_bb & (1ULL << to))) {
                MoveInfo info = apply_move(Move{sq, to});

                if (!in_check(side ^ 1))
                    legal.push_back({Move{sq, to}, 0});

                undo_move(Move{sq, to}, info);
            }
        }
    }
}

// =============================
// Castling 
// =============================
if (!king_in_check) {

    // Get actual king square
    int ksq;

#ifdef _MSC_VER
    _BitScanForward64((unsigned long*)&ksq, king);
#else
    ksq = __builtin_ctzll(king);
#endif


    // ---------- WHITE ----------
    if (side == 0 && ksq == 4) {
        bool has_q_rook = (bitboards[3] & (1ULL << 0)) != 0;
        bool has_k_rook = (bitboards[3] & (1ULL << 7)) != 0;

        // King side: e1 → g1
        if (has_k_rook &&
            (castling & 1) &&
            !(all_pieces & ((1ULL << 5) | (1ULL << 6))) &&
            !is_square_attacked(5, 1) &&
            !is_square_attacked(6, 1))
        {
            legal.push_back({Move{4, 6}, 50}); // small bonus helps search
        }

        // Queen side: e1 → c1
        if (has_q_rook &&
            (castling & 2) &&
            !(all_pieces & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
            !is_square_attacked(3, 1) &&
            !is_square_attacked(2, 1))
        {
            legal.push_back({Move{4, 2}, 50});
        }
    }

    // ---------- BLACK ----------
    if (side == 1 && ksq == 60) {
        bool has_q_rook = (bitboards[9] & (1ULL << 56)) != 0;
        bool has_k_rook = (bitboards[9] & (1ULL << 63)) != 0;

        // King side: e8 → g8
        if (has_k_rook &&
            (castling & 4) &&
            !(all_pieces & ((1ULL << 61) | (1ULL << 62))) &&
            !is_square_attacked(61, 0) &&
            !is_square_attacked(62, 0))
        {
            legal.push_back({Move{60, 62}, 50});
        }

        // Queen side: e8 → c8
        if (has_q_rook &&
            (castling & 8) &&
            !(all_pieces & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
            !is_square_attacked(59, 0) &&
            !is_square_attacked(58, 0))
        {
            legal.push_back({Move{60, 58}, 50});
        }
    }
}

    // Sliding pieces
    auto gen_slides = [&](uint64_t bb,const int*dirs){
        uint64_t t=bb;
        while(t){
            int sq=pop_lsb(t), r=bit_to_row(sq), c=bit_to_col(sq);
            for(int i=0;i<8;i+=2){
                int dr=dirs[i], dc=dirs[i+1];
                int rr=r+dr, cc=c+dc;
                while(rr>=0&&rr<8&&cc>=0&&cc<8){
                    int to=rr*8+cc;
                    if(own_pieces&(1ULL<<to)) break;
                    if(opp_king_bb&(1ULL<<to)) break;
                    try_move(sq,to);
                    if(opp_pieces&(1ULL<<to)) break;
                    rr+=dr; cc+=dc;
                }
            }
        }
    };

    const int DIAG[8]={-1,-1,-1,1,1,-1,1,1};
    const int ORTH[8]={-1,0,1,0,0,-1,0,1};

    gen_slides(bishops,DIAG);
    gen_slides(rooks,ORTH);
    gen_slides(queens,ORTH);
    gen_slides(queens,DIAG);

    return legal;
}
std::vector<std::pair<Move,int>> Board::generate_tactical_moves_scored() {
    std::vector<std::pair<Move,int>> tactical;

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
    uint64_t opp_king_bb = (side == 0) ? bitboards[11] : bitboards[5];
    bool king_in_check = in_check(side);

    auto score_tactical_move = [&](int from_sq, int to_sq, bool is_ep = false, bool is_promo = false) -> int {
        int attacker_type = -1;
        int victim_type = -1;

        for (int i = 0; i < 12; ++i) {
            if (bitboards[i] & (1ULL << from_sq)) attacker_type = i;
            if (!is_ep && (bitboards[i] & (1ULL << to_sq))) victim_type = i;
        }

        int score = 0;
        if (attacker_type != -1 && victim_type != -1) {
            score = mvv_lva_score(attacker_type, victim_type);
        }

        if (is_ep) score += 1000;
        if (is_promo) score += 2000;

        return score;
    };

    int king_sq;
#ifdef _MSC_VER
    _BitScanForward64((unsigned long*)&king_sq, king);
#else
    king_sq = __builtin_ctzll(king);
#endif

    uint64_t sensitive = 0ULL;

    const int ORTH_DIRS[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    const int DIAG_DIRS[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};

    auto add_ray = [&](int dr,int dc){
        int r = bit_to_row(king_sq), c = bit_to_col(king_sq);
        r += dr; c += dc;
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            int sq = r * 8 + c;
            if (all_pieces & (1ULL << sq)) {
                sensitive |= (1ULL << sq);
                break;
            }
            r += dr; c += dc;
        }
    };

    for (auto &d : ORTH_DIRS) add_ray(d[0], d[1]);
    for (auto &d : DIAG_DIRS) add_ray(d[0], d[1]);

    auto try_tactical_move = [&](int from, int to, int score) {
        if (!king_in_check && !(sensitive & (1ULL << from))) {
            tactical.push_back({Move{from, to}, score});
        } else {
            Move m{from, to};
            MoveInfo info = apply_move(m);
            if (!in_check(side ^ 1)) {
                tactical.push_back({m, score});
            }
            undo_move(m, info);
        }
    };

    // -------------------------
    // Pawns: captures, ep, promotions
    // -------------------------
    uint64_t temp = pawns;
    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq);
        int c = bit_to_col(sq);

        // Diagonal captures and EP
        for (int dc = -1; dc <= 1; dc += 2) {
            int tr = r + (side == 0 ? 1 : -1);
            int tc = c + dc;
            if (tr < 0 || tr >= 8 || tc < 0 || tc >= 8) continue;

            int to = tr * 8 + tc;
            bool is_capture = (opp_pieces & (1ULL << to)) != 0;
            bool is_ep = (ep_file == tc && tr == (side == 0 ? 5 : 2));

            if (is_capture || is_ep) {
                bool is_promo = (side == 0 ? (tr == 7) : (tr == 0));
                if (!(opp_king_bb & (1ULL << to))) {
                    int score = score_tactical_move(sq, to, is_ep, is_promo);
                    try_tactical_move(sq, to, score);
                }
            }
        }

        // Quiet promotion pushes
        int fwd = sq + (side == 0 ? 8 : -8);
        if (fwd >= 0 && fwd < 64 && !(all_pieces & (1ULL << fwd))) {
            int tr = bit_to_row(fwd);
            bool is_promo = (side == 0 ? (tr == 7) : (tr == 0));
            if (is_promo) {
                int score = score_tactical_move(sq, fwd, false, true);
                try_tactical_move(sq, fwd, score);
            }
        }
    }

    // -------------------------
    // Knights: captures only
    // -------------------------
    const int KN[8][2] = {
        {-2,-1},{-2,1},{-1,-2},{-1,2},
        {1,-2},{1,2},{2,-1},{2,1}
    };

    temp = knights;
    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq), c = bit_to_col(sq);

        for (auto &o : KN) {
            int tr = r + o[0], tc = c + o[1];
            if (tr < 0 || tr >= 8 || tc < 0 || tc >= 8) continue;

            int to = tr * 8 + tc;
            if ((opp_pieces & (1ULL << to)) && !(opp_king_bb & (1ULL << to))) {
                int score = score_tactical_move(sq, to);
                try_tactical_move(sq, to, score);
            }
        }
    }

    // -------------------------
    // King: captures only
    // -------------------------
    const int KDIR[8][2] = {
        {-1,-1},{-1,0},{-1,1},
        {0,-1},        {0,1},
        {1,-1},{1,0},{1,1}
    };

    temp = king;
    while (temp) {
        int sq = pop_lsb(temp);
        int r = bit_to_row(sq), c = bit_to_col(sq);

        for (auto &o : KDIR) {
            int tr = r + o[0], tc = c + o[1];
            if (tr < 0 || tr >= 8 || tc < 0 || tc >= 8) continue;

            int to = tr * 8 + tc;
            if ((opp_pieces & (1ULL << to)) &&
                !(own_pieces & (1ULL << to)) &&
                !(opp_king_bb & (1ULL << to))) {
                Move m{sq, to};
                MoveInfo info = apply_move(m);
                if (!in_check(side ^ 1)) {
                    tactical.push_back({m, score_tactical_move(sq, to)});
                }
                undo_move(m, info);
            }
        }
    }

    // -------------------------
    // Sliding pieces: captures only
    // -------------------------
    auto gen_tactical_slides = [&](uint64_t bb, const int* dirs) {
        uint64_t t = bb;
        while (t) {
            int sq = pop_lsb(t);
            int r = bit_to_row(sq), c = bit_to_col(sq);

            for (int i = 0; i < 8; i += 2) {
                int dr = dirs[i], dc = dirs[i + 1];
                int rr = r + dr, cc = c + dc;

                while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
                    int to = rr * 8 + cc;
                    uint64_t mask = (1ULL << to);

                    if (own_pieces & mask) break;

                    if (opp_king_bb & mask) break;

                    if (opp_pieces & mask) {
                        int score = score_tactical_move(sq, to);
                        try_tactical_move(sq, to, score);
                        break;
                    }

                    // quiet square -> continue ray, but do not emit move
                    rr += dr;
                    cc += dc;
                }
            }
        }
    };

    const int DIAG[8] = {-1,-1,-1,1,1,-1,1,1};
    const int ORTH[8] = {-1,0,1,0,0,-1,0,1};

    gen_tactical_slides(bishops, DIAG);
    gen_tactical_slides(rooks, ORTH);
    gen_tactical_slides(queens, ORTH);
    gen_tactical_slides(queens, DIAG);

    std::sort(tactical.begin(), tactical.end(),
              [](const std::pair<Move,int>& a, const std::pair<Move,int>& b) {
                  return a.second > b.second;
              });

    return tactical;
}


// -----------------------------
// Evaluate board
// -----------------------------
int Board::evaluate() {
    int score = 0;

    for (int piece = 0; piece < 12; ++piece) {
        uint64_t bb = bitboards[piece];
        while (bb) {
            int sq = pop_lsb(bb);
            int sq_index;

            // Flip the board for black pieces so PSTs are mirrored
            if (piece < 6) {
                sq_index = sq;         // white piece
            } else {
                sq_index = 63 - sq;    // black piece
            }

            int piece_value = piece_values[piece];
            int pst_value = PST_TABLES[piece][sq_index];

            // Add for white pieces, subtract for black
            if (piece < 6)
                score += piece_value + pst_value;
            else
                score -= piece_value + pst_value;
        }
    }

    // If it's black's turn, invert the score so positive is good for side to move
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
float Board::evaluate_onnx() const {
    auto& session = get_session();

    static constexpr std::array<int64_t, 2> board_shape{1, 768};
    static constexpr std::array<int64_t, 2> stm_shape{1, 1};
    static constexpr std::array<const char*, 2> input_names{"board", "stm"};
    static constexpr std::array<const char*, 1> output_names{"eval"};

    auto prep_start = std::chrono::high_resolution_clock::now();

    // Fixed-size stack buffers instead of heap vectors
    std::array<float, 768> board_tensor{};
    std::array<float, 1> stm_tensor_val{};

    // Fill only occupied squares using bit scans
    for (int piece = 0; piece < 12; ++piece) {
        uint64_t bb = bitboards[piece];
        while (bb) {
            int sq;
#ifdef _MSC_VER
            unsigned long idx;
            _BitScanForward64(&idx, bb);
            sq = static_cast<int>(idx);
#else
            sq = __builtin_ctzll(bb);
#endif
            board_tensor[piece * 64 + sq] = 1.0f;
            bb &= (bb - 1);
        }
    }

    stm_tensor_val[0] = (side == 0) ? 1.0f : 0.0f;

    Ort::Value board_tensor_ort = Ort::Value::CreateTensor<float>(
        get_memory_info(),
        board_tensor.data(),
        board_tensor.size(),
        board_shape.data(),
        board_shape.size()
    );

    Ort::Value stm_tensor_ort = Ort::Value::CreateTensor<float>(
        get_memory_info(),
        stm_tensor_val.data(),
        stm_tensor_val.size(),
        stm_shape.data(),
        stm_shape.size()
    );

    std::array<Ort::Value, 2> input_tensors{
        std::move(board_tensor_ort),
        std::move(stm_tensor_ort)
    };

    auto prep_end = std::chrono::high_resolution_clock::now();
    auto run_start = prep_end;

    auto output_tensors = session.Run(
        get_run_options(),
        input_names.data(),
        input_tensors.data(),
        input_tensors.size(),
        output_names.data(),
        output_names.size()
    );

    auto run_end = std::chrono::high_resolution_clock::now();

    // g_onnx_stats.calls++;
    // g_onnx_stats.prep_ms += std::chrono::duration<double, std::milli>(prep_end - prep_start).count();
    // g_onnx_stats.run_ms  += std::chrono::duration<double, std::milli>(run_end - run_start).count();

    float* out_ptr = output_tensors.front().GetTensorMutableData<float>();
    return *out_ptr;
}



int Board::evaluate_nn() const {
    // g_stats.nn_calls++;
    float raw = evaluate_onnx();  // white-perspective
    if (side == 1) raw = -raw;    // invert for black to move
    return static_cast<int>(raw * 1000.0f);
}
int quiescence_nn(Board &board, int alpha, int beta, 
                  int stand_pat_override = -999999, int qs_depth = 3) {
    // g_stats.qnodes++;
    int stand_pat = (stand_pat_override != -999999) 
                  ? stand_pat_override 
                  : board.evaluate();  

    if (qs_depth == 0) return stand_pat;  

    constexpr int DELTA_MARGIN = 100;
    if (stand_pat + DELTA_MARGIN < alpha) return alpha;
    if (stand_pat >= beta) return beta;
    if (alpha < stand_pat) alpha = stand_pat;

    auto moves_scored = experimental_search_enabled()
        ? board.generate_tactical_moves_scored()
        : board.generate_moves_scored();

    if (moves_scored.empty()) {
        bool in_check = board.in_check(board.side);
        return in_check ? -90000 : alpha;
    }

    for (auto &m_pair : moves_scored) {
        Move &m = m_pair.first;
        Board::MoveInfo info = board.apply_move(m);

        bool is_capture_or_promo = info.captured_piece_type != -1 || info.promotion != -1;
        if (experimental_search_enabled() || is_capture_or_promo) {
            int score = -quiescence_nn(board, -beta, -alpha, -999999, qs_depth - 1);
            board.undo_move(m, info);
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        } else {
            board.undo_move(m, info);
        }
    }

    return alpha;
}
int negamax_nn(Board &board, int depth, int alpha, int beta,bool lastMoveWasZeroing, int ply = 0, bool nullMoveAllowed = true){
                
    // g_stats.nodes++;

   // ── TT probe ─────────────────────────────────────────────────────────
uint64_t hash = compute_hash(board);
// ── Repetition detection ──────────────────────────────────────────────
int repeat_count = 0;
for (const auto& h : game_history) {
    if (h == hash) repeat_count++;
}
if (repeat_count >= 2) return 0;  // third repetition = draw

int tt_idx = hash & (TT_SIZE - 1);
TTEntry& tte = tt[tt_idx];
Move tt_move{0, 0};

if (tte.hash == hash && tte.depth >= depth && tte.generation == tt_generation) {
    // g_stats.tt_hits++;

    // Verify stored move belongs to current side before trusting score
    uint64_t own = (board.side == 0)
        ? (board.bitboards[0]|board.bitboards[1]|board.bitboards[2]
          |board.bitboards[3]|board.bitboards[4]|board.bitboards[5])
        : (board.bitboards[6]|board.bitboards[7]|board.bitboards[8]
          |board.bitboards[9]|board.bitboards[10]|board.bitboards[11]);

    bool move_valid = (tte.from == tte.to) ||
                      (own & (1ULL << tte.from));

    if (move_valid) {
        if (tte.flag == TT_EXACT) return tte.score;
        if (tte.flag == TT_LOWER && tte.score > alpha) alpha = tte.score;
        if (tte.flag == TT_UPPER && tte.score < beta)  beta  = tte.score;
        if (alpha >= beta) return tte.score;
    }
}

// Always use TT best move for ordering if hash matches
if (tte.hash == hash) {
    Move candidate;
    candidate.from_sq = tte.from;
    candidate.to_sq   = tte.to;

    uint64_t own = (board.side == 0)
        ? (board.bitboards[0]|board.bitboards[1]|board.bitboards[2]
          |board.bitboards[3]|board.bitboards[4]|board.bitboards[5])
        : (board.bitboards[6]|board.bitboards[7]|board.bitboards[8]
          |board.bitboards[9]|board.bitboards[10]|board.bitboards[11]);

    if (own & (1ULL << candidate.from_sq)) {
        tt_move = candidate;
    }
}

    // ── TB probe ─────────────────────────────────────────────────────────
   if (TB_LARGEST > 0) {
    uint64_t all = 0;
    for (int i = 0; i < 12; i++) all |= board.bitboards[i];
    if (popcount64(all) <= (int)TB_LARGEST) {
        int wdl = probe_wdl(board);
        if (wdl != -99) {
            // g_stats.tb_hits++;
            return wdl_to_score(wdl, depth);
        }
    }
}
if (depth == 0) {
    int nn = board.evaluate_nn();
    if (experimental_search_enabled()) {
        return quiescence_nn(board, alpha, beta, nn);
    }
    int pst     = board.evaluate();
    int blended = (nn * 6 + pst * 4) / 10;  
    return quiescence_nn(board, alpha, beta, blended);
}
    
//    // ── Null Move Pruning ─────────────────────────────────────────────────
bool in_check = board.in_check(board.side);
if (nullMoveAllowed && !in_check && depth >= 3) {
    int saved_ep = board.ep_file;  // ← save first
    
    board.side   ^= 1;
    board.ep_file = -1;

    int null_score = -negamax_nn(board, depth - 3, -beta, -beta + 1,
                                  false, ply + 1, false);

    board.side    ^= 1;
    board.ep_file  = saved_ep;  

    if (null_score >= beta) {
        // g_stats.beta_cuts++;
        return beta;
    }
}

    int orig_alpha = alpha;
    int maxEval    = -1000000;
    Move bestMove{0, 0};

    auto moves_scored = board.generate_moves_scored();
    if (moves_scored.empty()) {
        return in_check ? (-90000 + ply) : 0;
    }

    // ── TT move ordering ─────────────────────────────────────────────────
    if (experimental_search_enabled()) {
        apply_experimental_ordering(board, moves_scored, tt_move, ply);
    } else {
        if (tt_move.from_sq != tt_move.to_sq) {
            for (auto& mp : moves_scored) {
                if (mp.first.from_sq == tt_move.from_sq &&
                    mp.first.to_sq   == tt_move.to_sq) {
                    mp.second += 10000;
                    break;
                }
            }
        }

        std::sort(moves_scored.begin(), moves_scored.end(),
                  [](const std::pair<Move,int>& a, const std::pair<Move,int>& b) {
                      return a.second > b.second;
                  });
    }

    int move_count = 0;
    for (int move_idx = 0; move_idx < static_cast<int>(moves_scored.size()); ++move_idx) {
        auto& m_pair = experimental_search_enabled()
            ? moves_scored[select_best_remaining(moves_scored, move_idx)]
            : moves_scored[move_idx];
        Move &m = m_pair.first;
        move_count++;

        bool zeroing = false;
        uint64_t opp = (board.side == 0)
            ? (board.bitboards[6]|board.bitboards[7]|board.bitboards[8]
              |board.bitboards[9]|board.bitboards[10]|board.bitboards[11])
            : (board.bitboards[0]|board.bitboards[1]|board.bitboards[2]
              |board.bitboards[3]|board.bitboards[4]|board.bitboards[5]);
        if (opp & (1ULL << m.to_sq)) zeroing = true;
        if (board.side == 0 && (board.bitboards[0] & (1ULL << m.from_sq))) zeroing = true;
        if (board.side == 1 && (board.bitboards[6] & (1ULL << m.from_sq))) zeroing = true;

        bool quiet_move = is_quiet_move(board, m);
        Board::MoveInfo info = board.apply_move(m);
        int eval = -1000000;

        if (experimental_search_enabled()) {
            bool do_lmr = depth >= 3 && move_count >= 4 && quiet_move && !in_check;
            if (move_count == 1) {
                eval = -negamax_nn(board, depth - 1, -beta, -alpha, zeroing, ply + 1, true);
            } else {
                int reduction = do_lmr ? 1 + (depth >= 6 ? 1 : 0) : 0;
                int search_depth = std::max(0, depth - 1 - reduction);
                eval = -negamax_nn(board, search_depth, -alpha - 1, -alpha, zeroing, ply + 1, true);
                if (eval > alpha && eval < beta) {
                    eval = -negamax_nn(board, depth - 1, -beta, -alpha, zeroing, ply + 1, true);
                }
            }
        } else {
            eval = -negamax_nn(board, depth - 1, -beta, -alpha, zeroing, ply + 1, true);
        }
        board.undo_move(m, info);

        if (eval > maxEval) { maxEval = eval; bestMove = m; }
        if (eval > alpha)     alpha = eval;
        if (alpha >= beta) {
            if (experimental_search_enabled() && quiet_move) {
                int bonus = std::min(4000, depth * depth * 8);
                g_history_heuristic[board.side][m.from_sq][m.to_sq] += bonus;
                store_killer_move(ply, m);
            }
            // g_stats.beta_cuts++;
            // ── STORE lower bound ─────────────────────────────────────────
            tte.hash  = hash;
            tte.score = maxEval;
            tte.depth = (int16_t)depth;
            tte.flag  = (uint8_t)TT_LOWER;
            tte.from  = (uint8_t)bestMove.from_sq;
            tte.to    = (uint8_t)bestMove.to_sq;
            tte.generation = tt_generation;
            return maxEval;
        }
    }

    // ── STORE exact or upper bound ────────────────────────────────────────
    tte.hash  = hash;
    tte.score = maxEval;
    tte.depth = (int16_t)depth;
    tte.flag  = (uint8_t)(maxEval <= orig_alpha ? TT_UPPER : TT_EXACT);
    tte.from  = (uint8_t)bestMove.from_sq;
    tte.to    = (uint8_t)bestMove.to_sq;
    tte.generation = tt_generation;

    return maxEval;
}

Move Board::search_nn(int max_depth) {
    tt_generation++;
    init_zobrist();
    // g_stats.reset();
    // g_onnx_stats.reset();
    auto t0 = std::chrono::high_resolution_clock::now();
    auto root_legal = generate_moves_scored();
    if (root_legal.empty()) return Move{0, 0};

    // ── 1. Opening book ───────────────────────────────────────────────────
    if (!poly_book.empty()) {
        uint64_t key = compute_polyglot_key(bitboards, side, castling, ep_file);
        auto range = find_key_range(poly_book, key);

        if (range.first != range.second) {
            uint64_t totalWeight = 0;
            for (size_t i = range.first; i < range.second; ++i) {
                uint64_t adjusted = static_cast<uint64_t>(
                    std::sqrt(static_cast<double>(poly_book[i].weight)));
                if (adjusted == 0) adjusted = 1;
                totalWeight += adjusted;
            }
            if (totalWeight == 0) totalWeight = 1;

            std::uniform_int_distribution<uint64_t> dist(0, totalWeight - 1);
            uint64_t r = dist(rng);
            uint64_t cumulative = 0;
            PolyBookEntry chosen = poly_book[range.first];

            for (size_t i = range.first; i < range.second; ++i) {
                uint64_t adjusted = static_cast<uint64_t>(
                    std::sqrt(static_cast<double>(poly_book[i].weight)));
                if (adjusted == 0) adjusted = 1;
                cumulative += adjusted;
                if (r < cumulative) { chosen = poly_book[i]; break; }
            }

            int to   = (chosen.move >> 0) & 0x3F;
            int from = (chosen.move >> 6) & 0x3F;

            bool is_king_move = false;
            if (bitboards[5]  & (1ULL << from)) is_king_move = true;
            if (bitboards[11] & (1ULL << from)) is_king_move = true;
            if (is_king_move) {
                if (to == from + 3) to = from + 2;
                if (to == from - 4) to = from - 2;
            }

            Move m; m.from_sq = from; m.to_sq = to;
            if (move_in_list(m, root_legal)) return m;
            std::cout << "BOOK MOVE ILLEGAL BLOCKED: from=" << m.from_sq
                      << " to=" << m.to_sq
                      << " side=" << side << "\n";
        }
    }

    // ── 2. TB root probe ──────────────────────────────────────────────────
    if (TB_LARGEST > 0) {
        uint64_t all = bitboards[0]|bitboards[1]|bitboards[2]|bitboards[3]
                      |bitboards[4]|bitboards[5]|bitboards[6]|bitboards[7]
                      |bitboards[8]|bitboards[9]|bitboards[10]|bitboards[11];

        if (popcount64(all) <= (int)TB_LARGEST) {
            uint64_t white   = bitboards[0]|bitboards[1]|bitboards[2]
                             |bitboards[3]|bitboards[4]|bitboards[5];
            uint64_t black   = bitboards[6]|bitboards[7]|bitboards[8]
                             |bitboards[9]|bitboards[10]|bitboards[11];
            uint64_t kings   = bitboards[5] | bitboards[11];
            uint64_t queens  = bitboards[4] | bitboards[10];
            uint64_t rooks   = bitboards[3] | bitboards[9];
            uint64_t bishops = bitboards[2] | bitboards[8];
            uint64_t knights = bitboards[1] | bitboards[7];
            uint64_t pawns   = bitboards[0] | bitboards[6];
            unsigned ep_sq   = (ep_file >= 0)
                ? ((side == 0) ? (unsigned)(5*8 + ep_file)
                               : (unsigned)(2*8 + ep_file))
                : 0u;

            TbRootMoves results;
            int ok = tb_probe_root_dtz(
                white, black, kings, queens, rooks, bishops, knights, pawns,
                0, ep_sq, side == 0, true, &results);

            if (ok && results.size > 0) {
                // g_stats.tb_root_hit++;
                int      bestRank  = INT_MIN;
                uint16_t bestPMove = results.moves[0].move;
                for (unsigned i = 0; i < results.size; i++) {
                    if ((int)results.moves[i].tbRank > bestRank) {
                        bestRank  = (int)results.moves[i].tbRank;
                        bestPMove = results.moves[i].move;
                    }
                }
                Move m;
                m.from_sq = (int)PYRRHIC_MOVE_FROM(bestPMove);
                m.to_sq   = (int)PYRRHIC_MOVE_TO(bestPMove);
                m.promotion = (int)PYRRHIC_MOVE_FLAGS(bestPMove);
                if (move_in_list(m, root_legal)) {
                    std::cout << "TB ROOT MOVE USED: from=" << m.from_sq
                              << " to=" << m.to_sq
                              << " side=" << side
                              << " rank=" << bestRank
                              << " promo=" << m.promotion << "\n";
                    return m;
                }
                std::cout << "TB MOVE ILLEGAL BLOCKED: from=" << m.from_sq
                          << " to=" << m.to_sq
                          << " side=" << side
                          << " rank=" << bestRank
                          << " promo=" << m.promotion
                          << " legal_count=" << root_legal.size() << "\n";
                print_move_list_debug("TB ROOT LEGAL MOVES:", root_legal);
                std::cout << "TB FALLBACK TO SEARCH\n";
            }
        }
    }

    // ── 3. Iterative deepening ────────────────────────────────────────────
    Move bestMove{0, 0};
    int  bestScore = -1000000;

    bestMove = root_legal[0].first;  // safe default

    for (int iter_depth = 1; iter_depth <= max_depth; iter_depth++) {
        auto search_root_once = [&](int iter_alpha, int iter_beta) -> std::pair<Move, int> {
            auto moves = generate_moves_scored();
            if (moves.empty()) return {Move{0, 0}, -1000000};

            uint64_t root_hash = compute_hash(*this);
            int      root_idx  = root_hash & (TT_SIZE - 1);
            TTEntry& root_tte  = tt[root_idx];
            Move root_tt_move{0, 0};
            if (root_tte.hash == root_hash &&
                root_tte.generation == tt_generation) {
                root_tt_move.from_sq = root_tte.from;
                root_tt_move.to_sq = root_tte.to;
            }

            if (experimental_search_enabled()) {
                apply_experimental_ordering(*this, moves, root_tt_move, 0, true);
            } else {
                if (root_tt_move.from_sq != root_tt_move.to_sq) {
                    for (auto& mp : moves) {
                        if (mp.first.from_sq == root_tt_move.from_sq &&
                            mp.first.to_sq == root_tt_move.to_sq) {
                            mp.second += 10000;
                            break;
                        }
                    }
                }
                std::sort(moves.begin(), moves.end(),
                          [](const std::pair<Move,int>& a, const std::pair<Move,int>& b) {
                              return a.second > b.second;
                          });
            }

            Move iterBest = moves[0].first;
            int iterScore = -1000000;

            for (int i = 0; i < static_cast<int>(moves.size()); ++i) {
                auto& m = experimental_search_enabled()
                    ? moves[select_best_remaining(moves, i)]
                    : moves[i];

                bool zeroing = false;
                uint64_t opp = (side == 0)
                    ? (bitboards[6]|bitboards[7]|bitboards[8]
                      |bitboards[9]|bitboards[10]|bitboards[11])
                    : (bitboards[0]|bitboards[1]|bitboards[2]
                      |bitboards[3]|bitboards[4]|bitboards[5]);
                if (opp & (1ULL << m.first.to_sq)) zeroing = true;
                if (side == 0 && (bitboards[0] & (1ULL << m.first.from_sq))) zeroing = true;
                if (side == 1 && (bitboards[6] & (1ULL << m.first.from_sq))) zeroing = true;

                MoveInfo info = apply_move(m.first);
                int score;
                if (experimental_search_enabled() && i > 0) {
                    score = -negamax_nn(*this, iter_depth - 1, -iter_alpha - 1, -iter_alpha, zeroing, 1, true);
                    if (score > iter_alpha && score < iter_beta) {
                        score = -negamax_nn(*this, iter_depth - 1, -iter_beta, -iter_alpha, zeroing, 1, true);
                    }
                } else {
                    score = -negamax_nn(*this, iter_depth - 1, -iter_beta, -iter_alpha, zeroing, 1, true);
                }
                undo_move(m.first, info);

                if (score > iterScore) {
                    iterScore = score;
                    iterBest = m.first;
                }
                if (score > iter_alpha) iter_alpha = score;
                if (iter_alpha >= iter_beta) break;
            }

            return {iterBest, iterScore};
        };

        int iter_alpha = -1000000;
        int iter_beta = 1000000;
        if (experimental_search_enabled() && iter_depth > 1) {
            int window = 40;
            iter_alpha = std::max(-1000000, bestScore - window);
            iter_beta = std::min(1000000, bestScore + window);
        }

        Move iterBest{0, 0};
        int iterScore = -1000000;
        while (true) {
            auto result = search_root_once(iter_alpha, iter_beta);
            iterBest = result.first;
            iterScore = result.second;

            if (!experimental_search_enabled() || iter_depth == 1) break;
            if (iterScore <= iter_alpha) {
                iter_alpha = std::max(-1000000, iter_alpha - 80);
                continue;
            }
            if (iterScore >= iter_beta) {
                iter_beta = std::min(1000000, iter_beta + 80);
                continue;
            }
            break;
        }

        // ── Check 1: verify iterBest is in legal move list ────────────────
        auto legal_now = generate_moves_scored();
        bool found_in_legal = false;
        for (auto& mp : legal_now) {
            if (mp.first.from_sq == iterBest.from_sq &&
                mp.first.to_sq   == iterBest.to_sq) {
                found_in_legal = true;
                break;
            }
        }
        if (!found_in_legal) {
            std::cout << "ILLEGAL ITER BEST BLOCKED depth=" << iter_depth
                      << " from=" << iterBest.from_sq
                      << " to=" << iterBest.to_sq << "\n";
            if (!legal_now.empty()) {
                iterBest = legal_now[0].first;
            }
        }

        bestMove  = iterBest;
        bestScore = iterScore;

        // std::cout << "  [ID] depth=" << iter_depth
        //   << " score=" << iterScore
        //   << " move=(" << sq_to_str(iterBest.from_sq)
        //   << "->" << sq_to_str(iterBest.to_sq) << ")\n";
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    // g_stats.print(ms);
    // g_onnx_stats.print();

    // ── Check 2: final validation against legal move list ─────────────────
    auto final_legal = generate_moves_scored();
    bool final_valid = false;
    for (auto& mp : final_legal) {
        if (mp.first.from_sq == bestMove.from_sq &&
            mp.first.to_sq   == bestMove.to_sq) {
            final_valid = true;
            break;
        }
    }
    if (!final_valid) {
        std::cout << "FINAL MOVE ILLEGAL BLOCKED: from=" << bestMove.from_sq
                  << " to=" << bestMove.to_sq
                  << " side=" << side << "\n";
        if (!final_legal.empty()) {
            std::cout << "Falling back to: " << final_legal[0].first.from_sq
                      << "->" << final_legal[0].first.to_sq << "\n";
            return final_legal[0].first;
        }
    }

    return bestMove;
}

Move Board::search_nn_experimental(int max_depth) {
    int saved = g_experimental_search_override;
    g_experimental_search_override = 1;
    decay_history_heuristic();
    clear_killer_moves();
    Move best = search_nn(max_depth);
    g_experimental_search_override = saved;
    return best;
}
//repetition detection:
void Board::push_position_hash(uint64_t hash) {
    game_history.push_back(hash);
}

void Board::clear_game_history() {
    game_history.clear();
}

uint64_t Board::get_current_hash() {
    init_zobrist();
    return compute_hash(*this);
}

 





