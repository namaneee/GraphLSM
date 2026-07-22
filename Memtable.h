#pragma once

/**
 * GraphLSM — Memtable.h
 * ─────────────────────────────────────────────────────────────────────────────
 * Memory-resident Skip List implementing MVCC versioned key-value storage.
 *
 * MVCC Key Schema:
 *   Internal key = "<user_key>@<timestamp_uint64>"
 *   Sorted by: (user_key ASC, timestamp DESC)
 *   → Most recent version is always encountered FIRST during forward iteration.
 *     This is essential for O(log n) snapshot reads and correct SSTable layout.
 *
 * Timestamp contract:
 *   ALL timestamps are strictly uint64_t (Unix milliseconds).
 *   This eliminates any integer overflow risk during MVCC compaction sorting
 *   across the full 64-bit range (~584 million years of milliseconds).
 *
 * Skip List properties:
 *   - Max levels     : kMaxLevel  (16)
 *   - Level promotion: Geometric probability p = 0.25
 *   - Expected height: log_{1/p}(n) ≈ log_4(n)
 *
 * Time complexities:
 *   Put    : O(log n) expected
 *   Get    : O(log n) expected   [snapshot-aware: returns newest ver ≤ ts]
 *   Delete : O(log n) expected   [tombstone insertion, not structural removal]
 *   Scan   : O(k)                [k = number of keys in range]
 *   Flush  : O(n)                [full ordered iteration for SSTable write]
 *
 * Thread safety: NOT thread-safe. External locking required (future WAL layer).
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace graphlsm {

// ─── Constants ───────────────────────────────────────────────────────────────

inline constexpr int     kMaxLevel       = 16;
inline constexpr double  kLevelProbability = 0.25;

// Sentinel timestamp: a Put with this value marks a tombstone (logical delete).
inline constexpr uint64_t kTombstoneTimestamp = UINT64_MAX;

// ─── MVCC Internal Key ───────────────────────────────────────────────────────

/**
 * InternalKey encapsulates the MVCC composite key used inside the Skip List.
 *
 * Ordering invariant (enforced by operator<):
 *   1. Primary:   user_key ascending   (lexicographic)
 *   2. Secondary: timestamp DESCENDING (newest version first)
 *
 * Rationale: when we scan forward for a snapshot read at timestamp T,
 * the first entry whose user_key matches and whose timestamp ≤ T is
 * the correct version — no backward scan required.
 */
struct InternalKey {
    std::string user_key;
    uint64_t    timestamp;   // strictly uint64_t — see file header

    InternalKey() = default;
    InternalKey(std::string key, uint64_t ts)
        : user_key(std::move(key)), timestamp(ts) {}

    // Serialise to a single string for on-disk SSTable encoding.
    // Format: "<key_len:8 bytes big-endian><user_key><timestamp:8 bytes BE>"
    [[nodiscard]] std::string Encode() const;

    // Inverse of Encode(). Returns false on malformed input.
    [[nodiscard]] static bool Decode(const std::string& encoded,
                                     InternalKey& out);

    bool operator<(const InternalKey& rhs) const noexcept {
        if (user_key != rhs.user_key) return user_key < rhs.user_key;
        // Descending timestamp: LARGER timestamp = logically "smaller" key
        return timestamp > rhs.timestamp;
    }

    bool operator==(const InternalKey& rhs) const noexcept {
        return user_key == rhs.user_key && timestamp == rhs.timestamp;
    }
};

// ─── Skip List internals ─────────────────────────────────────────────────────

struct SkipNode {
    InternalKey  key;
    std::string  value;        // Empty string for tombstones
    bool         is_tombstone; // True iff this entry represents a deletion

    // Forward pointers — one per level. Raw owning pointers managed by
    // the SkipList arena. We use unique_ptr at level 0 to establish
    // ownership; higher levels are observer (raw) pointers into that chain.
    std::array<SkipNode*, kMaxLevel> forward;

    explicit SkipNode(InternalKey k, std::string v, bool tomb, int levels)
        : key(std::move(k))
        , value(std::move(v))
        , is_tombstone(tomb)
    {
        forward.fill(nullptr);
        (void)levels; // reserved for future arena allocation hint
    }
};

// ─── Memtable public API ─────────────────────────────────────────────────────

/**
 * Memtable wraps a Skip List and exposes the MVCC read/write interface
 * consumed by the WAL, the flush pipeline, and the graph layer above.
 */
class Memtable {
public:
    // ── Lifecycle ──────────────────────────────────────────────────────────

    Memtable();
    ~Memtable();

    // Non-copyable; move is fine.
    Memtable(const Memtable&)            = delete;
    Memtable& operator=(const Memtable&) = delete;
    Memtable(Memtable&&)                 = default;
    Memtable& operator=(Memtable&&)      = default;

    // ── Write path ─────────────────────────────────────────────────────────

    /**
     * Put — inserts or overwrites user_key at the given timestamp.
     *
     * @param user_key   Logical key (graph node ID, edge descriptor, …)
     * @param value      Arbitrary payload string
     * @param timestamp  uint64_t Unix-ms. MUST be monotonically increasing
     *                   per key for correct MVCC semantics. The caller
     *                   (WAL layer) is responsible for enforcing this.
     *
     * If an identical (user_key, timestamp) already exists, the value is
     * overwritten in-place (idempotent replay from WAL).
     *
     * Expected time: O(log n)
     */
    void Put(const std::string& user_key,
             const std::string& value,
             uint64_t           timestamp);

    /**
     * Delete — inserts a tombstone for user_key at timestamp.
     * Does NOT remove prior versions; compaction handles GC.
     *
     * Expected time: O(log n)
     */
    void Delete(const std::string& user_key, uint64_t timestamp);

    // ── Read path ──────────────────────────────────────────────────────────

    /**
     * Get — snapshot read.
     * Returns the value associated with user_key at the largest version
     * whose timestamp ≤ read_timestamp ("as-of" semantics).
     *
     * Returns std::nullopt if:
     *   • The key has never been written.
     *   • The most recent version ≤ read_timestamp is a tombstone.
     *
     * Expected time: O(log n)
     */
    [[nodiscard]] std::optional<std::string>
    Get(const std::string& user_key, uint64_t read_timestamp) const;

    // ── Iteration (for SSTable flush) ──────────────────────────────────────

    /**
     * A single versioned entry as seen by the flush pipeline.
     * Tombstones are included — the SSTable layer needs them for compaction.
     */
    struct Entry {
        InternalKey key;
        std::string value;
        bool        is_tombstone;
    };

    /**
     * GetAllEntries — returns all entries in Skip List order.
     * Order: (user_key ASC, timestamp DESC) — ready for direct SSTable write.
     *
     * Allocates one std::vector<Entry>; caller owns it.
     * Time: O(n)
     */
    [[nodiscard]] std::vector<Entry> GetAllEntries() const;

    // ── Capacity & metrics ─────────────────────────────────────────────────

    [[nodiscard]] size_t   ApproximateSizeBytes() const noexcept;
    [[nodiscard]] size_t   NumEntries()           const noexcept { return size_; }
    [[nodiscard]] bool     Empty()                const noexcept { return size_ == 0; }

    /**
     * SizeThresholdExceeded — used by the WAL/flush controller to decide
     * when to freeze this Memtable and flush it to an SSTable.
     */
    [[nodiscard]] bool SizeThresholdExceeded(size_t threshold_bytes) const noexcept {
        return ApproximateSizeBytes() >= threshold_bytes;
    }

private:
    // ── Skip List implementation ───────────────────────────────────────────

    // Owning sentinel head node. All user nodes are reachable from here.
    // Destructor walks forward[0] to free the full chain.
    std::unique_ptr<SkipNode> head_;

    int    current_max_level_; // Highest active level (0-indexed)
    size_t size_;              // Number of logical entries (incl. tombstones)
    size_t size_bytes_;        // Approximate memory footprint

    // ── Random level generator ─────────────────────────────────────────────
    mutable std::mt19937                          rng_;
    mutable std::uniform_real_distribution<double> dist_;

    /**
     * RandomLevel — geometric distribution with p = kLevelProbability.
     * Returns value in [1, kMaxLevel].
     * Expected value: 1 / (1 - p) ≈ 1.33 levels per node.
     */
    [[nodiscard]] int RandomLevel() const;

    /**
     * FindPredecessors — core Skip List descent.
     * Fills `update[i]` with the rightmost node at level i whose key < target.
     * Used by both Put and Delete to locate insertion point.
     *
     * Returns the node immediately following the last predecessor at level 0,
     * which is the candidate for an exact-match check.
     */
    SkipNode* FindPredecessors(const InternalKey& target,
                               std::array<SkipNode*, kMaxLevel>& update) const;

    /**
     * InsertNode — shared logic for Put and Delete.
     * Splices a new SkipNode into the list at the correct position.
     */
    void InsertNode(InternalKey ikey, std::string value, bool is_tombstone);

    /**
     * FindSnapshotNode — locates the SkipNode for (user_key, ts ≤ read_ts).
     * Returns nullptr if no such node exists.
     * Time: O(log n)
     */
    [[nodiscard]] const SkipNode*
    FindSnapshotNode(const std::string& user_key,
                     uint64_t           read_timestamp) const;
};

} // namespace graphlsm