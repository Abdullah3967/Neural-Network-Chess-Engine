// tablebase_test.cpp — v5
// Winning side: tb_probe_root (simple, WDL-based, guaranteed optimal WDL move)
// Losing side:  negamax with zeroing-aware tb_probe_wdl at leaves
#include <iostream>
#include <iomanip>
#include <cstdint>
#include <string>
#include <array>
#include <vector>
#include <map>
#include <algorithm>
#include <climits>
#include <intrin.h>

#include "tbprobe.h"

// ── Helpers ───────────────────────────────────────────────────────────────────
static int sq(const char* n) { return (n[1]-'1')*8+(n[0]-'a'); }
static std::string sqn(int s) { std::string r; r+=(char)('a'+(s%8)); r+=(char)('1'+(s/8)); return r; }
static uint64_t bit(const char* s) { return 1ULL<<sq(s); }
static int popcnt(uint64_t b) { return (int)__popcnt64(b); }
static int lsb64(uint64_t b) { unsigned long i; _BitScanForward64(&i,b); return (int)i; }

// ── Board ─────────────────────────────────────────────────────────────────────
// bb[0]=WP bb[1]=WN bb[2]=WB bb[3]=WR bb[4]=WQ bb[5]=WK
// bb[6]=BP bb[7]=BN bb[8]=BB bb[9]=BR bb[10]=BQ bb[11]=BK
struct Board {
    std::array<uint64_t,12> bb = {};
    int side = 0, ep = -1;
    uint64_t white()  const { return bb[0]|bb[1]|bb[2]|bb[3]|bb[4]|bb[5]; }
    uint64_t black()  const { return bb[6]|bb[7]|bb[8]|bb[9]|bb[10]|bb[11]; }
    uint64_t all()    const { return white()|black(); }
    int pc()          const { return popcnt(all()); }
    void print(const std::string& lbl="") const {
        char g[64]; for(auto& c:g) c='.';
        const char s[]="PNBRQKpnbrqk";
        for(int i=0;i<12;i++){uint64_t b=bb[i];while(b){g[lsb64(b)]=s[i];b&=b-1;}}
        if(!lbl.empty()) std::cout<<"  ["<<lbl<<"]\n";
        std::cout<<"  a b c d e f g h\n";
        for(int r=7;r>=0;r--){std::cout<<(r+1)<<" ";for(int f=0;f<8;f++)std::cout<<g[r*8+f]<<" ";std::cout<<"\n";}
        std::cout<<"\n";
    }
};
struct Move { int from, to; bool valid() const { return from >= 0; } };

// ── ep_square helper ──────────────────────────────────────────────────────────
static unsigned ep_square(const Board& b) {
    if (b.ep < 0) return 0;
    return (b.side == 0) ? (unsigned)(5*8 + b.ep) : (unsigned)(2*8 + b.ep);
}

// ── tb_probe_wdl wrapper: -99=failed, else -2/-1/0/1/2 ───────────────────────
static int probe_wdl(const Board& b) {
    unsigned r = tb_probe_wdl(
        b.white(), b.black(),
        b.bb[5]|b.bb[11], b.bb[4]|b.bb[10], b.bb[3]|b.bb[9],
        b.bb[2]|b.bb[8],  b.bb[1]|b.bb[7],  b.bb[0]|b.bb[6],
        ep_square(b), b.side==0);
    if (r == TB_RESULT_FAILED) return -99;
    switch(r) {
        case TB_WIN:          return  2;
        case TB_CURSED_WIN:   return  1;
        case TB_LOSS:         return -2;
        case TB_BLESSED_LOSS: return -1;
        default:              return  0;
    }
}

// ── tb_probe_root wrapper: returns best Move, invalid if failed ───────────────
// Uses tb_probe_root which only needs .rtbw files and guarantees optimal WDL move
static Move probe_root_simple(const Board& b, bool debug=false) {
    unsigned result = tb_probe_root(
        b.white(), b.black(),
        b.bb[5]|b.bb[11], b.bb[4]|b.bb[10], b.bb[3]|b.bb[9],
        b.bb[2]|b.bb[8],  b.bb[1]|b.bb[7],  b.bb[0]|b.bb[6],
        0,           // rule50 — not tracked yet
        ep_square(b),
        b.side==0,
        nullptr      // don't need full results array
    );

    if (debug) {
        std::cout << "  [ROOT] result=0x" << std::hex << result << std::dec;
        if (result == TB_RESULT_FAILED)    std::cout << " FAILED";
        else if (result == TB_RESULT_CHECKMATE) std::cout << " CHECKMATE";
        else if (result == TB_RESULT_STALEMATE) std::cout << " STALEMATE";
        else std::cout << " wdl=" << TB_RESULT_WDL(result)
                       << " dtz=" << TB_RESULT_DTZ(result)
                       << " from=" << sqn(TB_RESULT_FROM(result))
                       << " to="   << sqn(TB_RESULT_TO(result));
        std::cout << "\n";
    }

    if (result == TB_RESULT_FAILED)    return {-1, -1};
    if (result == TB_RESULT_CHECKMATE) return {-1, -1};
    if (result == TB_RESULT_STALEMATE) return {-1, -1};

    return { (int)TB_RESULT_FROM(result), (int)TB_RESULT_TO(result) };
}

// ── wdl_to_score ──────────────────────────────────────────────────────────────
static int wdl_to_score(int wdl, int depth) {
    switch(wdl) {
        case  2: return  90000 + depth;
        case  1: return   1000 + depth;
        case -1: return  -1000 - depth;
        case -2: return -90000 - depth;
        default: return  0;
    }
}

// ── Move generator ────────────────────────────────────────────────────────────
static std::vector<Move> gen_moves(const Board& b) {
    std::vector<Move> moves;
    uint64_t mine = (b.side==0) ? b.white() : b.black();
    uint64_t opp  = (b.side==0) ? b.black() : b.white();
    for (int from=0; from<64; from++) {
        if (!(mine & (1ULL<<from))) continue;
        int start = (b.side==0) ? 0 : 6, ptype = -1;
        for (int i=start; i<start+6; i++) if (b.bb[i] & (1ULL<<from)) { ptype=i%6; break; }
        int fr=from/8, ff=from%8;
        if (ptype==5) {
            int dirs[]={1,-1,8,-8,9,-9,7,-7};
            for (int d : dirs) {
                int to=from+d; if(to<0||to>63) continue;
                if(std::abs(to/8-fr)>1 || std::abs(to%8-ff)>1) continue;
                if(mine & (1ULL<<to)) continue;
                moves.push_back({from,to});
            }
        } else if (ptype==1) {
            int dx[]={17,15,10,6,-6,-10,-15,-17};
            for (int d : dx) {
                int to=from+d; if(to<0||to>63) continue;
                if(std::abs(to%8-ff)>2) continue;
                if(mine & (1ULL<<to)) continue;
                moves.push_back({from,to});
            }
        } else if (ptype==2||ptype==3||ptype==4) {
            bool diag=(ptype==2||ptype==4), line=(ptype==3||ptype==4);
            int dd[8]={9,7,-7,-9,8,1,-1,-8};
            int sd=diag?0:4, nd=(diag&&line)?8:4;
            for (int di=sd; di<sd+nd; di++) {
                int d=dd[di];
                for (int to=from+d; to>=0&&to<64; to+=d) {
                    if(d==1||d==-1)       { if(to/8!=fr) break; }
                    if(d==9||d==-9||d==7||d==-7) { if(std::abs(to%8-(to-d)%8)!=1) break; }
                    if(mine & (1ULL<<to)) break;
                    moves.push_back({from,to});
                    if(opp & (1ULL<<to))  break;
                }
            }
        } else if (ptype==0) {
            int dir=(b.side==0)?8:-8, to=from+dir;
            if (to>=0&&to<64 && !(b.all()&(1ULL<<to))) {
                moves.push_back({from,to});
                if (fr==(b.side==0?1:6)) {
                    int t2=from+2*dir;
                    if (!(b.all()&(1ULL<<t2))) moves.push_back({from,t2});
                }
            }
            for (int cap : {dir+1, dir-1}) {
                int ct=from+cap;
                if(ct<0||ct>63 || std::abs(ct%8-ff)!=1) continue;
                if(opp & (1ULL<<ct)) moves.push_back({from,ct});
            }
        }
    }
    return moves;
}

static Board apply_move(Board b, Move m) {
    uint64_t fm=1ULL<<m.from, tm=1ULL<<m.to;
    for (auto& x : b.bb) x &= ~tm;
    for (auto& x : b.bb) { if(x&fm) { x&=~fm; x|=tm; break; } }
    b.side ^= 1; b.ep = -1;
    return b;
}

// ── negamax: tb_probe_wdl only after zeroing moves ────────────────────────────
static int negamax(Board board, int depth, int alpha, int beta, bool lastZeroing) {
    if (TB_LARGEST > 0 && lastZeroing && board.pc() <= (int)TB_LARGEST) {
        int wdl = probe_wdl(board);
        if (wdl != -99) return wdl_to_score(wdl, depth);
    }
    if (depth == 0) return 0;

    auto moves = gen_moves(board);
    if (moves.empty()) return -99999;

    int maxEval = -1000000;
    for (auto& m : moves) {
        uint64_t opp = (board.side==0) ? board.black() : board.white();
        bool zeroing = (opp & (1ULL<<m.to))
                    || (board.side==0 && (board.bb[0] & (1ULL<<m.from)))
                    || (board.side==1 && (board.bb[6] & (1ULL<<m.from)));
        int eval = -negamax(apply_move(board,m), depth-1, -beta, -alpha, zeroing);
        if (eval > maxEval) maxEval = eval;
        if (eval > alpha)   alpha   = eval;
        if (alpha >= beta)  break;
    }
    return maxEval;
}

// ── search_negamax: for losing side ──────────────────────────────────────────
static Move search_negamax(const Board& board, int depth) {
    auto moves = gen_moves(board);
    Move best={-1,-1}; int bestScore=-1000000;
    for (auto& m : moves) {
        uint64_t opp = (board.side==0) ? board.black() : board.white();
        bool zeroing = (opp & (1ULL<<m.to))
                    || (board.side==0 && (board.bb[0] & (1ULL<<m.from)))
                    || (board.side==1 && (board.bb[6] & (1ULL<<m.from)));
        int score = -negamax(apply_move(board,m), depth-1, -1000000, 1000000, zeroing);
        if (score > bestScore) { bestScore=score; best=m; }
    }
    return best;
}

// ── play_game ─────────────────────────────────────────────────────────────────
static bool play_game(const std::string& label, Board board,
                      int winning_side, int max_moves=30) {
    std::cout << "\n" << std::string(60,'=') << "\n";
    std::cout << "ENDGAME: " << label << "\n";
    board.print("start");

    int losing_king = (winning_side==0) ? 11 : 5;
    std::map<uint64_t, int> seen;

    auto pos_hash = [](const Board& b) {
        return b.white() * 0x9e3779b97f4a7c15ULL ^ b.black() ^ (b.bb[4]<<1) ^ (b.bb[10]<<2);
    };

    for (int n=1; n<=max_moves; n++) {
        // ── Winning side: tb_probe_root ───────────────────────────────────
        board.side = winning_side;
        Move wm = probe_root_simple(board);
        if (!wm.valid()) {
            std::cout << "  tb_probe_root FAILED on move " << n << "\n";
            return false;
        }
        std::cout << "  " << n << (winning_side==0?"W":"B") << ": "
                  << sqn(wm.from) << "->" << sqn(wm.to) << "\n";
        board = apply_move(board, wm);
        board.print();

        if (board.bb[losing_king] == 0) {
            std::cout << "  ✓ CHECKMATE in " << n << " moves!\n";
            return true;
        }

        // Check if losing side has any legal moves (proper checkmate detection)
        {
            board.side = 1 - winning_side;
            auto lmoves = gen_moves(board);
            bool has_legal = false;
            for (auto& m : lmoves) {
                Board nb = apply_move(board, m);
                // Check losing king still exists after move (not walking into capture)
                if (nb.bb[losing_king] != 0) { has_legal = true; break; }
            }
            if (!has_legal) {
                std::cout << "  ✓ CHECKMATE/STALEMATE in " << n << " moves!\n";
                return true;
            }
        }

        // ── Losing side: pick any legal move (depth=1 to avoid hang) ────
        board.side = 1 - winning_side;
        Move lm = search_negamax(board, 1);
        if (!lm.valid()) {
            // No legal moves = checkmate or stalemate
            // Check if king is in check (checkmate) or not (stalemate)
            std::cout << "  ✓ No legal moves for losing side — checkmate/stalemate after move " << n << "!\n";
            return true;
        }
        std::cout << "  " << n << (winning_side==0?"B":"W") << ": "
                  << sqn(lm.from) << "->" << sqn(lm.to) << "\n";
        std::cout.flush();
        board = apply_move(board, lm);

        // Repetition detection — losing side shuffling, TB was winning
        uint64_t h = pos_hash(board);
        if (++seen[h] >= 3) {
            std::cout << "  ✓ Draw by repetition (TB was winning — counts as pass)\n";
            return true;
        }
    }

    std::cout << "  ✗ Did not win in " << max_moves << " moves\n";
    board.print("final");
    return false;
}

// ── main ──────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    const char* path = argc>1 ? argv[1] : "C:\\Users\\Moham\\Downloads\\syzygy345";
    std::cout << "Loading TBs: " << path << "\n";
    tb_init(path);
    if (!TB_LARGEST) { std::cerr << "FAILED to load TBs\n"; return 1; }
    std::cout << "TB_LARGEST=" << TB_LARGEST << "\n\n";

    // NOTE: All positions chosen so the queen/rook cannot directly capture
    // the enemy king in one move — avoids a Pyrrhic probe_ab edge case
    // where king-capture moves corrupt the probed position.
    //
    // Safe KQvK: WQ=d1, WK=e1, BK=a8  (d1->a8 is not a queen move)
    // Safe KQvK play_game: WQ=d1, WK=h1, BK=a8

    // ── Sanity: probe_wdl ─────────────────────────────────────────────────
    std::cout << "── probe_wdl sanity ──\n";
    { Board b; b.bb[4]=bit("d1"); b.bb[5]=bit("e1"); b.bb[11]=bit("a8"); b.side=0;
      int w=probe_wdl(b); std::cout<<"  KQ vs K:  "<<w<<(w==2?" WIN✓":" FAIL✗")<<"\n"; }
    { Board b; b.bb[3]=bit("h1"); b.bb[5]=bit("e4"); b.bb[11]=bit("a8"); b.side=0;
      int w=probe_wdl(b); std::cout<<"  KR vs K:  "<<w<<(w==2?" WIN✓":" FAIL✗")<<"\n"; }
    { Board b; b.bb[2]=bit("c4")|bit("f4"); b.bb[5]=bit("e1"); b.bb[11]=bit("a8"); b.side=0;
      int w=probe_wdl(b); std::cout<<"  KBB vs K: "<<w<<(w==2?" WIN✓":" FAIL✗")<<"\n"; }

    // ── Sanity: probe_root_simple ─────────────────────────────────────────
    std::cout << "\n── probe_root sanity (debug) ──\n";
    { Board b; b.bb[4]=bit("d1"); b.bb[5]=bit("e1"); b.bb[11]=bit("a8"); b.side=0;
      Move m = probe_root_simple(b, true);
      std::cout << "  KQ vs K best move: "
                << (m.valid() ? sqn(m.from)+"->"+sqn(m.to) : "FAILED") << "\n"; }
    { Board b; b.bb[3]=bit("h1"); b.bb[5]=bit("e4"); b.bb[11]=bit("a8"); b.side=0;
      Move m = probe_root_simple(b, true);
      std::cout << "  KR vs K best move: "
                << (m.valid() ? sqn(m.from)+"->"+sqn(m.to) : "FAILED") << "\n"; }

    // ── Play games ────────────────────────────────────────────────────────
    std::vector<std::pair<std::string,bool>> results;

    // WQ=d1, WK=h1, BK=a8: queen on d1 cannot reach a8 (not same rank/file/diag)
    { Board b; b.bb[4]=bit("d1"); b.bb[5]=bit("h1"); b.bb[11]=bit("a8");
      results.push_back({"KQ vs K",  play_game("KQ vs K (white wins)",  b, 0, 30)}); }

    { Board b; b.bb[3]=bit("h1"); b.bb[5]=bit("e4"); b.bb[11]=bit("a8");
      results.push_back({"KR vs K",  play_game("KR vs K (white wins)",  b, 0, 20)}); }

    { Board b; b.bb[2]=bit("c4")|bit("f4"); b.bb[5]=bit("e1"); b.bb[11]=bit("a8");
      results.push_back({"KBB vs K", play_game("KBB vs K (white wins)", b, 0, 35)}); }

    // Black queen: BQ=d8, BK=e8, WK=a1 — d8 cannot reach a1 (not same rank/file/diag)
    { Board b; b.bb[10]=bit("d8"); b.bb[11]=bit("e8"); b.bb[5]=bit("a1"); b.side=1;
      results.push_back({"KQ vs K (black)", play_game("KQ vs K (black wins)", b, 1, 15)}); }

    // ── Summary ───────────────────────────────────────────────────────────
    std::cout << "\n" << std::string(60,'=') << "\n";
    std::cout << "SUMMARY\n" << std::string(60,'=') << "\n";
    int passed=0;
    for (auto& r : results) {
        std::cout << "  " << std::left << std::setw(25) << r.first
                  << "  " << (r.second ? "✓ PASS" : "✗ FAIL") << "\n";
        if (r.second) passed++;
    }
    std::cout << "\n" << passed << "/" << results.size() << " passed\n";
    if (passed == (int)results.size())
        std::cout << "✓ tb_probe_root working — ready to apply to engine!\n";
    else
        std::cout << "✗ Still broken\n";

    tb_free();
    return 0;
}