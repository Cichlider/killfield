#pragma once

#include <array>
#include <cstdint>

namespace v4 {
inline constexpr int G4_SCHEMA_VERSION = 4;
inline constexpr int G4_SELF_DIM = 272;
inline constexpr int G4_MAX_BULLETS = 10;
inline constexpr int G4_BULLET_DIM = 28;
inline constexpr int G4_BULLET_HIDDEN = 96;
inline constexpr int G4_ATTN_HEADS = 4;
inline constexpr int G4_NUM_ACTIONS = 18;
inline constexpr int G4_DEFAULT_HIDDEN = 512;
inline constexpr int G4_DEFAULT_STEM = 2;
inline constexpr int G4_DEFAULT_POLICY = 2;
inline constexpr int G4_DEFAULT_VALUE = 2;
inline constexpr int G4_WDL_DIM = 3;
inline constexpr int G4_NET_INPUT = G4_SELF_DIM + 2 * G4_BULLET_HIDDEN;
inline constexpr int G4_QUANT_GROUP = 128;
inline constexpr int G4_DEFAULT_ACTIVE_CAP = 750;
inline constexpr char G4_NET_MAGIC[] = "V4NET004";
inline constexpr char G4_QMAT_MAGIC[] = "V4QMAT02";

inline constexpr std::array<std::int32_t, 12> G4_SCHEMA_CONSTANTS{
    G4_SCHEMA_VERSION, G4_SELF_DIM, G4_MAX_BULLETS, G4_BULLET_DIM, G4_BULLET_HIDDEN,
    G4_ATTN_HEADS, G4_NUM_ACTIONS, G4_DEFAULT_HIDDEN, G4_DEFAULT_STEM,
    G4_DEFAULT_POLICY, G4_DEFAULT_VALUE, G4_WDL_DIM
};

constexpr std::array<std::int32_t, 16> g4_net_header(
        int hidden = G4_DEFAULT_HIDDEN, int stem = G4_DEFAULT_STEM,
        int policy = G4_DEFAULT_POLICY, int value = G4_DEFAULT_VALUE,
        int act = 0, int flags = 0) {
    return {G4_SCHEMA_VERSION, G4_SELF_DIM, G4_MAX_BULLETS, G4_BULLET_DIM, G4_BULLET_HIDDEN,
            G4_ATTN_HEADS, G4_NUM_ACTIONS, hidden, stem, policy, value, G4_WDL_DIM,
            act, G4_QUANT_GROUP, flags, 0};
}
inline constexpr auto G4_NET_HEADER = g4_net_header();

inline constexpr std::array G4_PERM_ACT{4,5,2,3,0,1,10,11,8,9,6,7,16,17,14,15,12,13};
inline constexpr std::array G4_PERM_MOV9{2,1,0,5,4,3,8,7,6};
inline constexpr std::array G4_PERM_ARC8{0,1,3,2,5,4,7,6};

inline constexpr auto G4_PERM_SELF = [] {
    std::array<int, G4_SELF_DIM> p{};
    for (int i = 0; i < G4_SELF_DIM; ++i) p[i] = i;
    for (int r = 0; r < 16; ++r) p[54+r] = 54 + (16-r) % 16;
    for (int r = 0; r < 8; ++r) p[70+r] = 70 + (8-r) % 8;
    for (int i = 0; i < 25; ++i) p[78+i] = 78 + 5*(i/5) + 4 - i%5;
    for (int i = 0; i < 9; ++i) p[103+i] = 103 + 3*(i/3) + 2 - i%3;
    p[114] = 115;
    p[115] = 114;
    for (int i = 0; i < 18; ++i) p[146+i] = 146 + 3*(5-i/3) + i%3;
    for (int i = 0; i < 12; ++i) p[164+i] = 164 + 2*(5-i/2) + i%2;
    for (int i = 0; i < 10; ++i) p[176+i] = 176 + (i+5)%10;
    for (int i = 0; i < 8; ++i) p[186+i] = 186 + (i+4)%8;
    for (int start : {194, 211, 220, 229})
        for (int i = 0; i < 9; ++i) p[start+i] = start + G4_PERM_MOV9[i];
    for (int i = 0; i < 8; ++i) p[203+i] = 203 + G4_PERM_ARC8[i];
    return p;
}();

inline constexpr auto G4_SIGN_SELF = [] {
    std::array<int, G4_SELF_DIM> s{};
    s.fill(1);
    for (int i : {1,3,4,10,15,18,20,23,24,31,34,36,38,49,177,182,187,191,
                  254,255,259,260,264,265,267,269}) s[i] = -1;
    return s;
}();

inline constexpr auto G4_SIGN_BUL = [] {
    std::array<int, G4_BULLET_DIM> s{};
    s.fill(1);
    for (int i : {1,3,17,19,21,23,25}) s[i] = -1;
    return s;
}();

namespace g4_detail {
template<std::size_t N>
consteval bool involution(const std::array<int, N>& p) {
    for (std::size_t i = 0; i < N; ++i)
        if (p[i] < 0 || std::size_t(p[i]) >= N || p[p[i]] != int(i)) return false;
    return true;
}
}
static_assert(g4_detail::involution(G4_PERM_SELF));
static_assert(g4_detail::involution(G4_PERM_ACT));
static_assert(g4_detail::involution(G4_PERM_MOV9));
static_assert(g4_detail::involution(G4_PERM_ARC8));
static_assert([] {
    for (int i = 0; i < G4_SELF_DIM; ++i)
        if (G4_SIGN_SELF[i] * G4_SIGN_SELF[G4_PERM_SELF[i]] != 1) return false;
    for (int s : G4_SIGN_BUL) if (s * s != 1) return false;
    for (int i = 0; i < 18; ++i)
        if (G4_PERM_ACT[i] != 2 * G4_PERM_MOV9[i/2] + i%2) return false;
    return true;
}());
} // namespace v4
