#pragma once

#include <array>
#include <cstdint>

namespace v4 {
inline constexpr int V3_SCHEMA_VERSION = 3;
inline constexpr int V3_SELF_DIM = 200;
inline constexpr int V3_MAX_BULLETS = 10;
inline constexpr int V3_BULLET_DIM = 20;
inline constexpr int V3_NUM_ACTIONS = 18;
inline constexpr int V3_HIDDEN_DIM = 256;
inline constexpr int V3_BULLET_HIDDEN = 64;
inline constexpr int V3_RES_BLOCKS = 3;
inline constexpr int V3_WDL_DIM = 3;
inline constexpr int V3_NET_INPUT = V3_SELF_DIM + 2 * V3_BULLET_HIDDEN;
inline constexpr int V3_NET_PARAMETERS = 492694;
inline constexpr int V3_DEFAULT_ACTIVE_CAP = 750;

inline constexpr std::array<std::int32_t, 9> V3_SCHEMA = {
    V3_SCHEMA_VERSION, V3_SELF_DIM, V3_MAX_BULLETS, V3_BULLET_DIM,
    V3_NUM_ACTIONS, V3_HIDDEN_DIM, V3_BULLET_HIDDEN, V3_RES_BLOCKS, V3_WDL_DIM
};
inline constexpr std::array<std::int32_t, 10> V3_NET_HEADER = {
    V3_SCHEMA[0], V3_SCHEMA[1], V3_SCHEMA[2], V3_SCHEMA[3], V3_SCHEMA[4],
    V3_SCHEMA[5], V3_SCHEMA[6], V3_SCHEMA[7], V3_SCHEMA[8], 0
};
inline constexpr char V3_NET_MAGIC[] = "V4NET003";
inline constexpr int V3_NET_FILE_BYTES = 8 + sizeof(V3_NET_HEADER) + 4 * V3_NET_PARAMETERS;
static_assert(V3_NET_INPUT == 328 && V3_NET_FILE_BYTES == 1970824);
} // namespace v4
