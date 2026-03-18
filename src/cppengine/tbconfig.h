#pragma once

#include <stdint.h>

// ── Pyrrhic tbconfig.h ────────────────────────────────────────────────────
// Self-contained - no engine dependencies required.
// Square layout: A1=0, H8=63 (matches your engine)

// ── Popcount / LSB ────────────────────────────────────────────────────────
#ifdef _MSC_VER
#include <intrin.h>
static inline int TB_POPCNT_IMPL(uint64_t x) { return (int)__popcnt64(x); }
static inline int TB_LSB_IMPL(uint64_t b) {
    unsigned long idx; _BitScanForward64(&idx, b); return (int)idx;
}
#else
static inline int TB_POPCNT_IMPL(uint64_t x) { return __builtin_popcountll(x); }
static inline int TB_LSB_IMPL(uint64_t b)    { return __builtin_ctzll(b); }
#endif

#define PYRRHIC_POPCOUNT(b)   TB_POPCNT_IMPL(b)
#define PYRRHIC_LSB(b)        TB_LSB_IMPL(b)

// Pyrrhic passes a pointer directly: PYRRHIC_POPLSB(uint64_t *b)
// It expects the macro to pop the LSB from *b and return the square index
static inline int TB_POPLSB_IMPL(uint64_t *b) {
    int sq = TB_LSB_IMPL(*b);
    *b &= *b - 1;
    return sq;
}
#define PYRRHIC_POPLSB(b)     TB_POPLSB_IMPL(b)

// ── King attacks lookup ───────────────────────────────────────────────────
static const uint64_t TB_KING_ATK[64] = {
    0x302ULL,0x705ULL,0xE0AULL,0x1C14ULL,0x3828ULL,0x7050ULL,0xE0A0ULL,0xC040ULL,
    0x30203ULL,0x70507ULL,0xE0A0EULL,0x1C141CULL,0x382838ULL,0x705070ULL,0xE0A0E0ULL,0xC040C0ULL,
    0x3020300ULL,0x7050700ULL,0xE0A0E00ULL,0x1C141C00ULL,0x38283800ULL,0x70507000ULL,0xE0A0E000ULL,0xC040C000ULL,
    0x302030000ULL,0x705070000ULL,0xE0A0E0000ULL,0x1C141C0000ULL,0x3828380000ULL,0x7050700000ULL,0xE0A0E00000ULL,0xC040C00000ULL,
    0x30203000000ULL,0x70507000000ULL,0xE0A0E000000ULL,0x1C141C000000ULL,0x382838000000ULL,0x705070000000ULL,0xE0A0E0000000ULL,0xC040C0000000ULL,
    0x3020300000000ULL,0x7050700000000ULL,0xE0A0E00000000ULL,0x1C141C00000000ULL,0x38283800000000ULL,0x70507000000000ULL,0xE0A0E000000000ULL,0xC040C000000000ULL,
    0x302030000000000ULL,0x705070000000000ULL,0xE0A0E0000000000ULL,0x1C141C0000000000ULL,0x3828380000000000ULL,0x7050700000000000ULL,0xE0A0E00000000000ULL,0xC040C00000000000ULL,
    0x203000000000000ULL,0x507000000000000ULL,0xA0E000000000000ULL,0x141C000000000000ULL,0x2838000000000000ULL,0x5070000000000000ULL,0xA0E0000000000000ULL,0x40C0000000000000ULL,
};

// ── Knight attacks lookup ─────────────────────────────────────────────────
static const uint64_t TB_KNIGHT_ATK[64] = {
    0x20400ULL,0x50800ULL,0xA1100ULL,0x142200ULL,0x284400ULL,0x508800ULL,0xA01000ULL,0x402000ULL,
    0x2040004ULL,0x5080008ULL,0xA110011ULL,0x14220022ULL,0x28440044ULL,0x50880088ULL,0xA0100010ULL,0x40200020ULL,
    0x204000402ULL,0x508000805ULL,0xA1100110AULL,0x1422002214ULL,0x2844004428ULL,0x5088008850ULL,0xA0100010A0ULL,0x4020002040ULL,
    0x20400040200ULL,0x50800080500ULL,0xA1100110A00ULL,0x142200221400ULL,0x284400442800ULL,0x508800885000ULL,0xA0100010A000ULL,0x40200020400ULL,
    0x2040004020000ULL,0x5080008050000ULL,0xA1100110A0000ULL,0x14220022140000ULL,0x28440044280000ULL,0x50880088500000ULL,0xA0100010A00000ULL,0x4020002040000ULL,
    0x204000402000000ULL,0x508000805000000ULL,0xA1100110A000000ULL,0x1422002214000000ULL,0x2844004428000000ULL,0x5088008850000000ULL,0xA0100010A0000000ULL,0x4020002040000000ULL,
    0x400040200000000ULL,0x800080500000000ULL,0x1100110A00000000ULL,0x2200221400000000ULL,0x4400442800000000ULL,0x8800885000000000ULL,0x100010A000000000ULL,0x2000204000000000ULL,
    0x4020000000000ULL,0x8050000000000ULL,0x110A0000000000ULL,0x22140000000000ULL,0x44280000000000ULL,0x88500000000000ULL,0x10A00000000000ULL,0x20400000000000ULL,
};

// ── Sliding piece attacks (classical) ────────────────────────────────────
static inline uint64_t tb_rook_atk(int sq, uint64_t occ) {
    uint64_t a = 0; int r = sq/8, f = sq%8;
    for (int i=r+1;i<8;i++){a|=(1ULL<<(i*8+f));if(occ&(1ULL<<(i*8+f)))break;}
    for (int i=r-1;i>=0;i--){a|=(1ULL<<(i*8+f));if(occ&(1ULL<<(i*8+f)))break;}
    for (int i=f+1;i<8;i++){a|=(1ULL<<(r*8+i));if(occ&(1ULL<<(r*8+i)))break;}
    for (int i=f-1;i>=0;i--){a|=(1ULL<<(r*8+i));if(occ&(1ULL<<(r*8+i)))break;}
    return a;
}

static inline uint64_t tb_bishop_atk(int sq, uint64_t occ) {
    uint64_t a = 0; int r = sq/8, f = sq%8;
    for (int i=1;r+i<8&&f+i<8;i++){a|=(1ULL<<((r+i)*8+(f+i)));if(occ&(1ULL<<((r+i)*8+(f+i))))break;}
    for (int i=1;r+i<8&&f-i>=0;i++){a|=(1ULL<<((r+i)*8+(f-i)));if(occ&(1ULL<<((r+i)*8+(f-i))))break;}
    for (int i=1;r-i>=0&&f+i<8;i++){a|=(1ULL<<((r-i)*8+(f+i)));if(occ&(1ULL<<((r-i)*8+(f+i))))break;}
    for (int i=1;r-i>=0&&f-i>=0;i++){a|=(1ULL<<((r-i)*8+(f-i)));if(occ&(1ULL<<((r-i)*8+(f-i))))break;}
    return a;
}

// ── Macros Pyrrhic requires ───────────────────────────────────────────────
static inline uint64_t tb_king_attacks_calc(int sq) {
    uint64_t attacks = 0ULL;
    int r = sq / 8;
    int f = sq % 8;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
            if (dr == 0 && df == 0) continue;
            int nr = r + dr;
            int nf = f + df;
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                attacks |= 1ULL << (nr * 8 + nf);
            }
        }
    }
    return attacks;
}

static inline uint64_t tb_knight_attacks_calc(int sq) {
    static const int dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static const int df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    uint64_t attacks = 0ULL;
    int r = sq / 8;
    int f = sq % 8;
    for (int i = 0; i < 8; ++i) {
        int nr = r + dr[i];
        int nf = f + df[i];
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
            attacks |= 1ULL << (nr * 8 + nf);
        }
    }
    return attacks;
}

#define PYRRHIC_KING_ATTACKS(sq)          tb_king_attacks_calc((sq))
#define PYRRHIC_KNIGHT_ATTACKS(sq)        tb_knight_attacks_calc((sq))
#define PYRRHIC_ROOK_ATTACKS(sq, occ)     tb_rook_atk((sq),(occ))
#define PYRRHIC_BISHOP_ATTACKS(sq, occ)   tb_bishop_atk((sq),(occ))
#define PYRRHIC_QUEEN_ATTACKS(sq, occ)    (tb_rook_atk((sq),(occ))|tb_bishop_atk((sq),(occ)))

#define PYRRHIC_PAWN_ATTACKS(sq, color) \
    ((color) == PYRRHIC_WHITE ? \
        ((((1ULL<<(sq)) << 7) & ~0x0101010101010101ULL) | \
         (((1ULL<<(sq)) << 9) & ~0x8080808080808080ULL)) : \
        ((((1ULL<<(sq)) >> 7) & ~0x8080808080808080ULL) | \
         (((1ULL<<(sq)) >> 9) & ~0x0101010101010101ULL)))
