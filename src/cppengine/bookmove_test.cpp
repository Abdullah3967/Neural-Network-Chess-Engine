#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <array>
#include <cstdint>
#include "polyglot_keys.h"
#include <string>
#include <iomanip>

#pragma pack(push, 1)
struct PolyBookEntry {
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
};
#pragma pack(pop)

static_assert(sizeof(PolyBookEntry) == 16, "PolyBookEntry must be 16 bytes");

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

std::string square_to_str(int sq) {
    return std::string() + (char)('a' + (sq % 8)) + (char)('1' + (sq / 8));
}

void query_book(const std::vector<PolyBookEntry>& book, uint64_t key, const std::string& label) {
    std::cout << "\n--- " << label << " ---\n";
    std::cout << "Key: 0x" << std::hex << key << std::dec << "\n";
    auto range = find_key_range(book, key);
    if (range.first == range.second) {
        std::cout << "  >> NO book moves found.\n";
        return;
    }
    std::cout << "  >> Book moves found (" << (range.second - range.first) << "):\n";
    for (size_t i = range.first; i < range.second; ++i) {
        auto& e = book[i];
        int to   = (e.move >> 0) & 0x3F;
        int from = (e.move >> 6) & 0x3F;
        std::cout << "     " << square_to_str(from) << " -> " << square_to_str(to)
                  << "  (weight=" << e.weight << ")\n";
    }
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

int main() {
    const std::string bookfile = "book123.bin";

    auto book = load_polyglot_book(bookfile);
    std::cout << "Book entries loaded: " << book.size() << "\n";

    std::array<uint64_t,12> startpos_bb = {
        0x000000000000FF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL
    };
    std::array<uint64_t,12> e4_bb = {
        0x000000001000EF00ULL, 0x0000000000000042ULL, 0x0000000000000024ULL,
        0x0000000000000081ULL, 0x0000000000000008ULL, 0x0000000000000010ULL,
        0x00FF000000000000ULL, 0x4200000000000000ULL, 0x2400000000000000ULL,
        0x8100000000000000ULL, 0x0800000000000000ULL, 0x1000000000000000ULL
    };

    uint64_t key_start = compute_polyglot_key(startpos_bb, 0, 0b1111, -1);
    uint64_t key_e4    = compute_polyglot_key(e4_bb, 1, 0b1111, -1);

    std::cout << "\n==========================================\n";
    std::cout << "KEY SUMMARY\n";
    std::cout << "==========================================\n";
    std::cout << "Start key : 0x" << std::hex << key_start
              << (key_start == 0x463b96181691fc9cULL ? "  MATCH" : "  MISMATCH") << "\n";
    std::cout << "E4 key    : 0x" << std::hex << key_e4
              << (key_e4 == 0x823c9b50fd114196ULL ? "  MATCH" : "  MISMATCH") << "\n\n";
    std::cout << std::dec;

    query_book(book, key_start, "Start position");
    query_book(book, key_e4,    "After e2e4");

    return 0;
}