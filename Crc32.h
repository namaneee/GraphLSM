#pragma once

/**
 * GraphLSM — CRC32.h
 * ─────────────────────────────────────────────────────────────────────────────
 * Self-contained CRC32 (ISO 3309 / ITU-T V.42 polynomial 0xEDB88320).
 * Table is computed at first use and cached in a constexpr-friendly array.
 *
 * No external libraries. No zlib. Pure C++17.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include <array>
#include <cstdint>
#include <cstring>

namespace graphlsm {

namespace crc32_detail {

// Reflected polynomial for CRC-32/ISO-HDLC (same as zlib crc32).
inline constexpr uint32_t kPoly = 0xEDB88320U;

// Build the 256-entry lookup table at compile time.
inline constexpr std::array<uint32_t, 256> MakeTable() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t crc = i;
        for (int j = 0; j < 8; ++j) {
            crc = (crc >> 1) ^ ((crc & 1u) ? kPoly : 0u);
        }
        table[i] = crc;
    }
    return table;
}

inline constexpr auto kTable = MakeTable();

} // namespace crc32_detail

/**
 * Compute CRC32 of `len` bytes starting at `data`.
 *
 * Usage:
 *   uint32_t crc = CRC32(data, len);
 *
 * Incremental (streaming):
 *   uint32_t crc = 0;
 *   crc = CRC32Update(crc, buf1, len1);
 *   crc = CRC32Update(crc, buf2, len2);
 *   crc ^= 0xFFFFFFFFU;  // finalise
 */
inline uint32_t CRC32Update(uint32_t crc,
                             const void* data,
                             size_t      len) noexcept
{
    crc = ~crc; // pre-condition (equivalent to XOR with 0xFFFFFFFF)
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ crc32_detail::kTable[(crc ^ bytes[i]) & 0xFFu];
    }
    return ~crc; // post-condition
}

/**
 * One-shot CRC32 over a contiguous buffer.
 */
inline uint32_t CRC32(const void* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ crc32_detail::kTable[(crc ^ bytes[i]) & 0xFFu];
    }
    return crc ^ 0xFFFFFFFFU;
}

/**
 * Convenience: CRC32 of a std::string.
 */
inline uint32_t CRC32(const std::string& s) noexcept {
    return CRC32(s.data(), s.size());
}

} // namespace graphlsm