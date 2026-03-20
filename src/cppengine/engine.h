#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <string>
#include "tbprobe.h"
#include "api.h"




#pragma pack(push, 1)

struct Move {
    int from_sq; // 0..63
    int to_sq;   // 0..63
    int promotion = 0; // 0 none, otherwise PYRRHIC_FLAG_* style promo code
};

struct PolyBookEntry {   
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
};

#pragma pack(pop)

extern std::vector<PolyBookEntry> poly_book;

class Board {
public:
    std::array<uint64_t,12> bitboards;
    int side;
    int castling;
    int ep_file;

    bool is_square_attacked(int sq, int by_side) const;
    bool in_check(int side) const;
    float evaluate_onnx() const;
    int evaluate_nn() const;
    Move search_nn(int depth);
    Move search_nn_experimental(int depth);
    uint64_t perft(int depth);
    void push_position_hash(uint64_t hash);
    void clear_game_history();
    uint64_t get_current_hash();

    void from_python(const std::array<uint64_t,12>& bb, int s, int cast, int ep);


    struct MoveInfo {
        uint64_t captured_piece_bb = 0;
        int captured_piece_type = -1;
        int from_sq;
        int to_sq;
        int promotion = -1;
        bool castling = false;
        int rook_from = -1;
        int rook_to = -1;
        int prev_ep = -1;
        int prev_castling = 0;
        int moving_piece_type = -1;
    };

    MoveInfo apply_move(const Move& m);
    void undo_move(const Move& m, const MoveInfo& info);

    std::vector<Move> generate_moves();
    int evaluate();
    Move search(int depth);
    Move search_iterative(int max_depth);

    std::vector<std::pair<Move,int>> generate_moves_scored();
    std::vector<std::pair<Move,int>> generate_tactical_moves_scored();
    
    
};
std::vector<PolyBookEntry> load_polyglot_book(const std::string& path);
std::pair<size_t,size_t> find_key_range(const std::vector<PolyBookEntry>& book, uint64_t key);
    uint64_t compute_polyglot_key(const std::array<uint64_t,12>& bitboards, int side, int castling, int ep_file);
