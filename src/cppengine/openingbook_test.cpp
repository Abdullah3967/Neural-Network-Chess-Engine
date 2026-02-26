#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <string>
#include "engine.h"
#include <cstdint>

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

uint16_t byteswap16(uint16_t x) {
    return (x >> 8) | (x << 8);
}

// Define global book vector (normally in engine.cpp)
std::vector<PolyBookEntry> poly_book;

// Minimal Polyglot loader (no ONNX, no pybind)
std::vector<PolyBookEntry> load_polyglot_book(const std::string& path) {
    std::vector<PolyBookEntry> book;
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        std::cout << "Failed to open book: " << path << "\n";
        return book;
    }

    PolyBookEntry entry;
  while (file.read(reinterpret_cast<char*>(&entry), sizeof(entry))) {
    entry.key    = byteswap64(entry.key);
    entry.move   = byteswap16(entry.move);
    entry.weight = byteswap16(entry.weight);
    book.push_back(entry);
}
    std::sort(book.begin(), book.end(),
              [](const PolyBookEntry& a, const PolyBookEntry& b) {
                  return a.key < b.key;
              });

    return book;
}



// find_key_range returns index range [first, second)
std::pair<size_t, size_t> find_key_range(
    const std::vector<PolyBookEntry>& book, uint64_t key)
{
    size_t left = 0, right = book.size();

    // lower_bound
    while (left < right) {
        size_t mid = (left + right) / 2;
        if (book[mid].key < key)
            left = mid + 1;
        else
            right = mid;
    }

    size_t start = left;

    // find end of range
    while (left < book.size() && book[left].key == key)
        left++;

    return { start, left };
}

std::string square_to_str(int sq) {
    char file = 'a' + (sq % 8);
    char rank = '1' + (sq / 8);
    return std::string() + file + rank;
}

int main() {
    // Load book
    poly_book = load_polyglot_book("komodo.bin");
    std::cout << "Book entries loaded: " << poly_book.size() << "\n";

    // Key after e2–e4
    uint64_t key = 0xcc439e52857404aaULL;
    std::cout << "Testing key: 0x" << std::hex << key << std::dec << "\n";

    // Query book
    auto range = find_key_range(poly_book, key);

    if (range.first == range.second) {
        std::cout << "No book moves found for this position.\n";
        return 0;
    }

    std::cout << "Book moves for this position:\n";
    for (size_t i = range.first; i < range.second; ++i) {
        auto &entry = poly_book[i];
        int to   = (entry.move >> 0) & 0x3F;
        int from = (entry.move >> 6) & 0x3F;

        std::cout << square_to_str(from) << " -> "
                  << square_to_str(to)
                  << " (weight=" << entry.weight << ")\n";
    }

    return 0;
}


