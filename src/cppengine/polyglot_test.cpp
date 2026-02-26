#include <iostream>
#include <array>
#include <cstdint>
#include "polyglot_keys.h"

// // Zobrist key computation
// uint64_t compute_polyglot_key(
//     const std::array<uint64_t,12>& bitboards,
//     int side, int castling, int ep_file
// ) {
//     uint64_t key = 0ULL;

//     for (int engine_piece = 0; engine_piece < 12; ++engine_piece) {
//         uint64_t bb = bitboards[engine_piece];
//   while (bb) {
// #ifdef _MSC_VER
//     unsigned long sq;
//     _BitScanForward64(&sq, bb);
// #else
//     int sq = __builtin_ctzll(bb);
// #endif
//     bb &= bb - 1;

//     int piece_type_index = engine_piece % 6;
//     int color_bit = (engine_piece < 6) ? 0 : 1;
//     int poly_piece = piece_type_index * 2 + color_bit;

//     int rank = sq / 8;
//     int file = sq % 8;
//     int poly_sq = (7 - rank) * 8 + file;  // vertical flip

//     int index = poly_piece * 64 + poly_sq;
//     key ^= Random64[index];
// }
//     }

//     if (castling & 1) key ^= Random64[768];
//     if (castling & 2) key ^= Random64[769];
//     if (castling & 4) key ^= Random64[770];
//     if (castling & 8) key ^= Random64[771];

//     if (ep_file >= 0 && ep_file <= 7)
//         key ^= Random64[772 + ep_file];

//     if (side == 0)
//         key ^= Random64[780];

//     return key;
// }

int main() {
    // Polyglot start position bitboards
    std::array<uint64_t,12> startpos_bb = {
        0x000000000000FF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL
    };
 std::array<uint64_t,12> e4_bb = {
    0x000000001000EF00ULL, // white pawns: e pawn on e4, others on rank 2
    0x0000000000000042ULL, // white knights
    0x0000000000000024ULL, // white bishops
    0x0000000000000081ULL, // white rooks
    0x0000000000000008ULL, // white queen
    0x0000000000000010ULL, // white king
    0x00FF000000000000ULL, // black pawns
    0x4200000000000000ULL, // black knights
    0x2400000000000000ULL, // black bishops
    0x8100000000000000ULL, // black rooks
    0x0800000000000000ULL, // black queen
    0x1000000000000000ULL  // black king
};

// After e4: black to move, all castling rights intact
// En passant: e4 was a double pawn push so ep square is e3
// BUT polyglot only sets ep_file if an enemy pawn can actually capture
// Since no black pawn is on d4 or f4, ep_file = -1
uint64_t key_e4 = compute_polyglot_key(e4_bb, 1, 0b1111, -1);
std::cout << "Post-e4 key: 0x" << std::hex << key_e4 << std::dec << std::endl;
if (key_e4 == 0xcc439e52857404aaULL)
    std::cout << "✅ e4 key MATCH!" << std::endl;
else
    std::cout << "❌ e4 key MISMATCH!" << std::endl;

    int side = 0;       // White to move
    int castling = 0b1111; // KQkq
    int ep_file = -1;   // No en-passant

    uint64_t key = compute_polyglot_key(startpos_bb, side, castling, ep_file);

    std::cout << "C++ computed key: 0x" << std::hex << key << std::dec << std::endl;
    uint64_t expected = 0x463b96181691fc9cULL;

    if (key == expected)
        std::cout << "✅ MATCH!" << std::endl;
    else
        std::cout << "❌ MISMATCH! Expected 0x" << std::hex << expected << std::dec << std::endl;

    return 0;
}