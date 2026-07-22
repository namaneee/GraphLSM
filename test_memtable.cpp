/**
 * GraphLSM — test_memtable.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * Comprehensive test suite for the MVCC Skip List Memtable.
 * Tests grouped by concern; each prints PASS/FAIL with diagnostics.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "Memtable.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

using namespace graphlsm;

// ─── Minimal test harness ────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_TRUE(expr)                                                      \
    do {                                                                       \
        if (!(expr)) {                                                         \
            std::cerr << "  FAIL  " << __FILE__ << ":" << __LINE__            \
                      << "  →  " << #expr << "\n";                            \
            ++g_fail;                                                          \
        } else {                                                               \
            ++g_pass;                                                          \
        }                                                                      \
    } while (false)

#define EXPECT_EQ(a, b) EXPECT_TRUE((a) == (b))
#define EXPECT_FALSE(expr) EXPECT_TRUE(!(expr))

// ─── Test sections ───────────────────────────────────────────────────────────

void test_empty_memtable() {
    std::cout << "\n[1] Empty Memtable\n";
    Memtable m;
    EXPECT_TRUE(m.Empty());
    EXPECT_EQ(m.NumEntries(), 0u);
    EXPECT_FALSE(m.Get("nonexistent", 1000ULL).has_value());
}

void test_single_put_get() {
    std::cout << "\n[2] Single Put → Get\n";
    Memtable m;
    m.Put("node:1", "Alice", 100ULL);

    // Exact timestamp match
    auto v = m.Get("node:1", 100ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, "Alice");

    // Read at later timestamp — should still return same version
    v = m.Get("node:1", 9999ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, "Alice");

    // Read before write — no version visible
    v = m.Get("node:1", 99ULL);
    EXPECT_FALSE(v.has_value());
}

void test_mvcc_multiple_versions() {
    std::cout << "\n[3] MVCC — Multiple versions, snapshot isolation\n";
    Memtable m;

    m.Put("node:1", "v1", 100ULL);
    m.Put("node:1", "v2", 200ULL);
    m.Put("node:1", "v3", 300ULL);

    EXPECT_EQ(m.NumEntries(), 3u);

    // Snapshot reads at each epoch
     // won't match; checked below
    EXPECT_FALSE(m.Get("node:1", 50ULL).has_value());

    EXPECT_EQ(*m.Get("node:1", 100ULL), "v1");
    EXPECT_EQ(*m.Get("node:1", 150ULL), "v1"); // between 100 and 200
    EXPECT_EQ(*m.Get("node:1", 200ULL), "v2");
    EXPECT_EQ(*m.Get("node:1", 250ULL), "v2");
    EXPECT_EQ(*m.Get("node:1", 300ULL), "v3");
    EXPECT_EQ(*m.Get("node:1", UINT64_MAX - 1), "v3"); // far future
}

void test_tombstone_delete() {
    std::cout << "\n[4] Tombstone Delete\n";
    Memtable m;

    m.Put("edge:A->B", "weight:5", 100ULL);
    EXPECT_TRUE(m.Get("edge:A->B", 100ULL).has_value());

    m.Delete("edge:A->B", 200ULL);

    // Before delete: still visible
    EXPECT_EQ(*m.Get("edge:A->B", 150ULL), "weight:5");

    // At or after delete: invisible (tombstone)
    EXPECT_FALSE(m.Get("edge:A->B", 200ULL).has_value());
    EXPECT_FALSE(m.Get("edge:A->B", 9999ULL).has_value());

    // Older version is still accessible (MVCC time-travel)
    EXPECT_EQ(*m.Get("edge:A->B", 100ULL), "weight:5");
}

void test_wal_replay_idempotency() {
    std::cout << "\n[5] WAL Replay — Idempotent re-insertion\n";
    Memtable m;

    m.Put("node:X", "initial", 500ULL);
    size_t entries_before = m.NumEntries();

    // Replaying the same (key, timestamp) must NOT grow the list
    m.Put("node:X", "replayed", 500ULL);
    EXPECT_EQ(m.NumEntries(), entries_before);

    // Value should reflect the latest replay
    EXPECT_EQ(*m.Get("node:X", 500ULL), "replayed");
}

void test_multiple_keys_isolation() {
    std::cout << "\n[6] Multiple independent keys\n";
    Memtable m;

    m.Put("A", "alpha", 10ULL);
    m.Put("B", "beta",  20ULL);
    m.Put("C", "gamma", 30ULL);

    EXPECT_EQ(*m.Get("A", 100ULL), "alpha");
    EXPECT_EQ(*m.Get("B", 100ULL), "beta");
    EXPECT_EQ(*m.Get("C", 100ULL), "gamma");

    // A key not present at all
    EXPECT_FALSE(m.Get("Z", 100ULL).has_value());
}

void test_get_all_entries_order() {
    std::cout << "\n[7] GetAllEntries — Ordering: (key ASC, timestamp DESC)\n";
    Memtable m;

    m.Put("b", "b1", 100ULL);
    m.Put("a", "a2", 200ULL);
    m.Put("a", "a1", 100ULL);
    m.Put("b", "b2", 200ULL);
    m.Delete("c", 150ULL);

    auto entries = m.GetAllEntries();
    EXPECT_EQ(entries.size(), 5u);

    // Expected order:
    //   ("a", 200)  ← newest a first
    //   ("a", 100)
    //   ("b", 200)  ← newest b first
    //   ("b", 100)
    //   ("c", 150)  ← tombstone

    EXPECT_EQ(entries[0].key.user_key, "a");
    EXPECT_EQ(entries[0].key.timestamp, 200ULL);
    EXPECT_EQ(entries[0].value, "a2");
    EXPECT_FALSE(entries[0].is_tombstone);

    EXPECT_EQ(entries[1].key.user_key, "a");
    EXPECT_EQ(entries[1].key.timestamp, 100ULL);

    EXPECT_EQ(entries[2].key.user_key, "b");
    EXPECT_EQ(entries[2].key.timestamp, 200ULL);

    EXPECT_EQ(entries[3].key.user_key, "b");
    EXPECT_EQ(entries[3].key.timestamp, 100ULL);

    EXPECT_EQ(entries[4].key.user_key, "c");
    EXPECT_TRUE(entries[4].is_tombstone);
}

void test_internal_key_encode_decode() {
    std::cout << "\n[8] InternalKey Encode/Decode round-trip\n";

    // Normal key
    InternalKey k1{"node:graph:1", 123456789012345ULL};
    auto encoded = k1.Encode();
    InternalKey k2;
    EXPECT_TRUE(InternalKey::Decode(encoded, k2));
    EXPECT_EQ(k1.user_key,  k2.user_key);
    EXPECT_EQ(k1.timestamp, k2.timestamp);

    // Empty user_key edge case
    InternalKey k3{"", 0ULL};
    EXPECT_TRUE(InternalKey::Decode(k3.Encode(), k2));
    EXPECT_EQ(k2.user_key, "");
    EXPECT_EQ(k2.timestamp, 0ULL);

    // Max timestamp (one below sentinel UINT64_MAX reserved for tombstone)
    InternalKey k4{"z", UINT64_MAX - 1};
    EXPECT_TRUE(InternalKey::Decode(k4.Encode(), k2));
    EXPECT_EQ(k2.timestamp, UINT64_MAX - 1);

    // Truncated input must return false
    std::string bad = encoded.substr(0, 4);
    EXPECT_FALSE(InternalKey::Decode(bad, k2));

    // Ordering: same key, newer timestamp sorts first
    InternalKey older{"same_key", 100ULL};
    InternalKey newer{"same_key", 200ULL};
    EXPECT_TRUE(newer < older); // DESC ordering
    EXPECT_FALSE(older < newer);
}

void test_reserved_timestamp_guard() {
    std::cout << "\n[9] Reserved timestamp UINT64_MAX rejection\n";
    Memtable m;

    bool threw = false;
    try {
        m.Put("key", "val", UINT64_MAX);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        m.Delete("key", UINT64_MAX);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

void test_size_tracking() {
    std::cout << "\n[10] Size tracking and threshold\n";
    Memtable m;

    EXPECT_EQ(m.ApproximateSizeBytes(), 0u);
    m.Put("node:big", std::string(1024, 'X'), 1ULL);
    EXPECT_TRUE(m.ApproximateSizeBytes() >= 1024u);

    // Threshold check
    EXPECT_FALSE(m.SizeThresholdExceeded(1u << 20)); // 1 MB — not exceeded
    EXPECT_TRUE(m.SizeThresholdExceeded(1u));         // 1 byte — exceeded
}

void test_large_scale_puts() {
    std::cout << "\n[11] Large-scale — 10,000 keys, correctness spot-check\n";
    Memtable m;
    constexpr int N = 10'000;

    for (int i = 0; i < N; ++i) {
        std::string key = "node:" + std::to_string(i);
        m.Put(key, "val_" + std::to_string(i), static_cast<uint64_t>(i + 1));
    }

    EXPECT_EQ(m.NumEntries(), static_cast<size_t>(N));

    // Spot-check boundaries
    EXPECT_EQ(*m.Get("node:0",      1ULL),              "val_0");
    EXPECT_EQ(*m.Get("node:9999",   static_cast<uint64_t>(N)), "val_9999");

    // Key not in set
    EXPECT_FALSE(m.Get("node:99999", UINT64_MAX - 1).has_value());
}

void test_time_travel_after_updates_and_deletes() {
    std::cout << "\n[12] Time-travel: interleaved updates and deletes\n";
    Memtable m;

    //  t=100: create edge
    m.Put("edge:1->2", "weight:1.0", 100ULL);
    //  t=200: update weight
    m.Put("edge:1->2", "weight:2.5", 200ULL);
    //  t=300: delete edge
    m.Delete("edge:1->2", 300ULL);
    //  t=400: re-create with new weight
    m.Put("edge:1->2", "weight:0.5", 400ULL);

    EXPECT_FALSE(m.Get("edge:1->2", 50ULL).has_value());
    EXPECT_EQ(*m.Get("edge:1->2", 100ULL), "weight:1.0");
    EXPECT_EQ(*m.Get("edge:1->2", 200ULL), "weight:2.5");
    EXPECT_EQ(*m.Get("edge:1->2", 250ULL), "weight:2.5");
    EXPECT_FALSE(m.Get("edge:1->2", 300ULL).has_value()); // tombstone
    EXPECT_FALSE(m.Get("edge:1->2", 350ULL).has_value()); // still deleted
    EXPECT_EQ(*m.Get("edge:1->2", 400ULL), "weight:0.5"); // resurrected
    EXPECT_EQ(*m.Get("edge:1->2", 9999ULL), "weight:0.5");
}

// ─── Main ────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "═══════════════════════════════════════════════════\n";
    std::cout << "  GraphLSM — Memtable Test Suite\n";
    std::cout << "═══════════════════════════════════════════════════\n";

    test_empty_memtable();
    test_single_put_get();
    test_mvcc_multiple_versions();
    test_tombstone_delete();
    test_wal_replay_idempotency();
    test_multiple_keys_isolation();
    test_get_all_entries_order();
    test_internal_key_encode_decode();
    test_reserved_timestamp_guard();
    test_size_tracking();
    test_large_scale_puts();
    test_time_travel_after_updates_and_deletes();

    std::cout << "\n═══════════════════════════════════════════════════\n";
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "═══════════════════════════════════════════════════\n";

    return (g_fail == 0) ? 0 : 1;
}