#pragma once
#include <array>
#include <cstdint>
#include <vector>

struct Move {
    int from_sq; // 0..63
    int to_sq;   // 0..63
};


class Board {
public:
    std::array<uint64_t,12> bitboards;
    int side;       // 0=white,1=black
    int castling;   // 4 bits: WK,WQ,BK,BQ
    int ep_file;    // -1 if none
    bool is_square_attacked(int sq, int by_side) const;
    bool in_check(int side) const;
    float Board::evaluate_onnx() const;
    int evaluate_nn() const; 
    Move search_nn(int depth);
    uint64_t perft(int depth);
    void perft_divide(int depth);
    void set_startpos();





    void from_python(const std::array<uint64_t,12>& bb, int s, int cast, int ep);
   

    struct MoveInfo {
        uint64_t captured_piece_bb = 0;
        int captured_piece_type = -1;
        int from_sq;
        int to_sq;
        int promotion = -1; // promoted piece type (0..5)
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
    

    
};
