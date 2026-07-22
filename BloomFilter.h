#pragma once

/**
 * GraphLSM — BloomFilter.h
 * ─────────────────────────────────────────────────────────────────────────────
 * Probabilistic set-membership filter for SSTable user-keys.
 *
 * ALGORITHM
 * ─────────
 * Standard Bloom filter with k independent hash functions implemented via
 * the Kirsch-Mitzenmacher double-hashing optimisation:
 *
 *   h1(key) = FNV-1a 32-bit                (primary hash)
 *   h2(key) = Murmur3 finalizer mix of h1  (secondary, avoids re-scanning key)
 *   h_i(key) = (h1 + i * h2) % num_bits_    i ∈ [0, k)
 *
 * Double-hashing with an odd h2 (enforced by h2 |= 1) provides uniform
 * coverage of bit positions with O(1) extra work per hash function beyond
 * the first — identical asymptotic quality to k independent hash functions.
 *
 * PARAMETERS
 * ──────────
 * bits_per_key : memory density (default 10).
 * k            : auto-computed as round(bits_per_key × ln 2).
 *                 bits=10 → k=7  (FPR ≈ 0.82%)
 *                 bits=8  → k=6  (FPR ≈ 2.2%)
 *                 bits=12 → k=8  (FPR ≈ 0.30%)
 *
 * GUARANTEE
 * ─────────
 * MayContain() returns false  →  key is DEFINITELY absent  (0 false negatives)
 * MayContain() returns true   →  key is PROBABLY present   (FPR per table above)
 *
 * SERIALISATION FORMAT
 * ────────────────────
 *  [0..7]   num_bits  (uint64_t BE)
 *  [8..11]  k         (uint32_t BE)
 *  [12..]   bit array (ceil(num_bits/8) bytes)
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace graphlsm {

class BloomFilter {
public:
    static constexpr int kDefaultBitsPerKey = 10;

    // ── Construction ───────────────────────────────────────────────────────

    /**
     * Create a filter pre-sized for `expected_keys` unique user-keys.
     * Minimum internal size is 64 bits to avoid degenerate modulo behaviour.
     */
    explicit BloomFilter(size_t expected_keys,
                         int    bits_per_key = kDefaultBitsPerKey);

    /**
     * Deserialise from raw bytes previously produced by Serialise().
     * @throws std::invalid_argument on truncated or malformed input.
     */
    [[nodiscard]] static BloomFilter
    FromBytes(const uint8_t* data, size_t len);

    // ── Write path ─────────────────────────────────────────────────────────

    /**
     * Add user_key to the filter.
     * Duplicate insertions are harmless (idempotent bit setting).
     */
    void Add(const std::string& user_key);

    // ── Read path ──────────────────────────────────────────────────────────

    /**
     * Returns false iff user_key is DEFINITELY absent.
     * Returns true  if user_key is probably present (may be a false positive).
     */
    [[nodiscard]] bool MayContain(const std::string& user_key) const noexcept;

    // ── Serialisation ──────────────────────────────────────────────────────

    /**
     * Serialise to a byte vector for writing to the SSTable filter block.
     * Format: num_bits(8B BE) + k(4B BE) + bit_array(ceil(num_bits/8) bytes)
     */
    [[nodiscard]] std::vector<uint8_t> Serialise() const;

    // ── Diagnostics ────────────────────────────────────────────────────────

    [[nodiscard]] size_t NumBits()    const noexcept { return num_bits_; }
    [[nodiscard]] int    NumHashFns() const noexcept { return k_; }

private:
    std::vector<uint8_t> bits_;     // packed bit array, ceil(num_bits_/8) bytes
    size_t               num_bits_; // total bit capacity
    int                  k_;        // number of hash probes per key

    // ── Hash functions ─────────────────────────────────────────────────────

    // FNV-1a 32-bit — primary hash, good avalanche, cache-friendly linear scan.
    [[nodiscard]] static uint32_t
    Hash1(const uint8_t* data, size_t len) noexcept;

    // Murmur3 finalizer applied to h1 — independent-looking secondary hash.
    // Always returns an odd value (|= 1u) so double-hashing achieves full
    // coverage: h1 + i*h2 for odd h2 visits all residues mod num_bits_
    // when num_bits_ is a power of 2, and near-full coverage otherwise.
    [[nodiscard]] static uint32_t Hash2(uint32_t h1) noexcept;

    // Returns (h1, h2) pair for a given key string.
    [[nodiscard]] std::pair<uint32_t, uint32_t>
    HashPair(const std::string& key) const noexcept;

    // ── Bit manipulation ───────────────────────────────────────────────────

    void SetBit(size_t idx) noexcept {
        bits_[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7u));
    }

    [[nodiscard]] bool GetBit(size_t idx) const noexcept {
        return ((bits_[idx >> 3] >> (idx & 7u)) & 1u) != 0u;
    }
};

} // namespace graphlsm