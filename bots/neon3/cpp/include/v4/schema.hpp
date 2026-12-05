#pragma once

#include <array>
#include <cstdint>

namespace v4 {
inline constexpr int V4_SCHEMA_VERSION = 2;
inline constexpr int SELF_DIM = 100;
inline constexpr int MAX_BULLETS = 10;
inline constexpr int BULLET_DIM = 20;
inline constexpr int NUM_ACTIONS = 18;
inline constexpr int HIDDEN_DIM = 256;
inline constexpr int BULLET_HIDDEN = 64;
inline constexpr int NET_INPUT = SELF_DIM + 2 * BULLET_HIDDEN;
static_assert(NET_INPUT == 228);
inline constexpr int DEFAULT_MAX_FRAMES = 900;
inline constexpr int IDLE_ACTION = 8;
inline constexpr std::array<std::int32_t, 7> SCHEMA = {
    V4_SCHEMA_VERSION, SELF_DIM, MAX_BULLETS, BULLET_DIM,
    NUM_ACTIONS, HIDDEN_DIM, BULLET_HIDDEN
};

constexpr int encode_action(int throttle, int turn, bool fire) {
    return (throttle + 1) * 6 + (turn + 1) * 2 + int(fire);
}

constexpr std::uint8_t action_bits(int action) {
    constexpr std::uint8_t throttle[] = {2, 0, 1};
    constexpr std::uint8_t turn[] = {4, 0, 8};
    return throttle[action / 6] | turn[(action % 6) / 2] | ((action & 1) ? 16 : 0);
}
} // namespace v4
