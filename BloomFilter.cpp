/**
 * GraphLSM — BloomFilter.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * See BloomFilter.h for design rationale and parameter tuning table.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "BloomFilter.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace graphlsm {

// ═══════════════════════════════════════════════════════════════════════════
// Construction
// ═══════════════════════════════════════════════════════════════════════════

BloomFilter::BloomFilter(size_t expected_keys, int bits_per_key) {
    // Total bits: at least 64 to prevent modulo-by-small-number clustering.
    const size_t raw = expected_keys
                     * static_cast<size_t>(std::max(1, bits_per_key));
    // Round up to a multiple of 8 for clean byte boundaries.
    num_bits_ = std::max<size_t>(64u, (raw + 7u) & ~7u);
    bits_.assign(num_bits_ / 8u, 0u);

    // Optimal k = (m/n) × ln 2 ≈ bits_per_key × 0.6931, clamped to [1, 20].
    k_ = std::max(1, std::min(20, static_cast<int>(
        std::round(static_cast<double>(bits_per_key) * 0.693147)
    )));
}

// ═══════════════════════════════════════════════════════════════════════════
// FromBytes — deserialise
// ═══════════════════════════════════════════════════════════════════════════

BloomFilter BloomFilter::FromBytes(const uint8_t* data, size_t len) {
    // Minimum: 8 (num_bits) + 4 (k) = 12 header bytes + ≥1 bit-array byte.
    if (len < 13u) {
        throw std::invalid_argument(
            "BloomFilter::FromBytes: data too short (" +
            std::to_string(len) + " bytes)");
    }

    // Parse num_bits (8-byte big-endian uint64_t).
    uint64_t num_bits_raw = 0;
    for (int i = 0; i < 8; ++i)
        num_bits_raw = (num_bits_raw << 8) | data[i];

    // Parse k (4-byte big-endian uint32_t).
    uint32_t k_raw = 0;
    for (int i = 8; i < 12; ++i)
        k_raw = (k_raw << 8) | data[i];

    const size_t byte_count = (static_cast<size_t>(num_bits_raw) + 7u) / 8u;
    if (len < 12u + byte_count) {
        throw std::invalid_argument(
            "BloomFilter::FromBytes: bit array truncated (need " +
            std::to_string(12 + byte_count) + " bytes, got " +
            std::to_string(len) + ")");
    }

    // Construct via zero-key path then overwrite internal state.
    BloomFilter f(0, 10);
    f.num_bits_ = static_cast<size_t>(num_bits_raw);
    f.k_        = static_cast<int>(k_raw);
    // Replace the default zero bits_ vector with the stored bit array.
    f.bits_.assign(data + 12, data + 12 + byte_count);
    return f;
}

// ═══════════════════════════════════════════════════════════════════════════
// Hash functions
// ═══════════════════════════════════════════════════════════════════════════

uint32_t BloomFilter::Hash1(const uint8_t* data, size_t len) noexcept {
    // FNV-1a 32-bit (Fowler–Noll–Vo hash, variant 1a).
    // Excellent avalanche, cache-friendly single byte-at-a-time scan.
    // Test vector: FNV1a("") = 0x811C9DC5, FNV1a("a") = 0xE40C292C.
    constexpr uint32_t kOffset = 2166136261u;
    constexpr uint32_t kPrime  = 16777619u;
    uint32_t h = kOffset;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= kPrime;
    }
    return h;
}

uint32_t BloomFilter::Hash2(uint32_t h1) noexcept {
    // Murmur3 32-bit finalizer (bit-mixing) applied to h1.
    // This produces an independent-looking second hash from the first without
    // re-reading the key — the core of the Kirsch-Mitzenmacher optimisation.
    // The |= 1u step ensures h2 is odd, which guarantees that the double-
    // hashing sequence h1 + i*h2 visits distinct positions on each step
    // when num_bits_ is a power-of-2 (and near-distinct otherwise).
    uint32_t h = h1;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h | 1u; // enforce odd
}

std::pair<uint32_t, uint32_t>
BloomFilter::HashPair(const std::string& key) const noexcept {
    const auto* d = reinterpret_cast<const uint8_t*>(key.data());
    const uint32_t h1 = Hash1(d, key.size());
    return {h1, Hash2(h1)};
}

// ═══════════════════════════════════════════════════════════════════════════
// Add / MayContain
// ═══════════════════════════════════════════════════════════════════════════

void BloomFilter::Add(const std::string& user_key) {
    auto [h1, h2] = HashPair(user_key);
    for (int i = 0; i < k_; ++i) {
        // h_i = h1 + i*h2 (computed in 64-bit to avoid overflow before modulo).
        const size_t idx =
            static_cast<size_t>(
                (static_cast<uint64_t>(h1) +
                 static_cast<uint64_t>(i) * static_cast<uint64_t>(h2))
                % static_cast<uint64_t>(num_bits_));
        SetBit(idx);
    }
}

bool BloomFilter::MayContain(const std::string& user_key) const noexcept {
    auto [h1, h2] = HashPair(user_key);
    for (int i = 0; i < k_; ++i) {
        const size_t idx =
            static_cast<size_t>(
                (static_cast<uint64_t>(h1) +
                 static_cast<uint64_t>(i) * static_cast<uint64_t>(h2))
                % static_cast<uint64_t>(num_bits_));
        if (!GetBit(idx)) return false; // definitely absent
    }
    return true; // probably present
}

// ═══════════════════════════════════════════════════════════════════════════
// Serialise
// ═══════════════════════════════════════════════════════════════════════════

std::vector<uint8_t> BloomFilter::Serialise() const {
    const size_t byte_count = (num_bits_ + 7u) / 8u;
    std::vector<uint8_t> out;
    out.reserve(12u + byte_count);

    // num_bits_ as 8-byte big-endian.
    for (int shift = 56; shift >= 0; shift -= 8)
        out.push_back(static_cast<uint8_t>((num_bits_ >> shift) & 0xFFu));

    // k_ as 4-byte big-endian.
    const auto ku = static_cast<uint32_t>(k_);
    for (int shift = 24; shift >= 0; shift -= 8)
        out.push_back(static_cast<uint8_t>((ku >> shift) & 0xFFu));

    // Bit array.
    out.insert(out.end(), bits_.begin(), bits_.end());
    return out;
}

} // namespace graphlsm