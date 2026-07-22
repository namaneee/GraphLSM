// ============================================================================
// test_compaction.cpp — Phase 1d: Compaction Test Suite
// GraphLSM Project
//
// Self-contained test binary.  No third-party testing framework required.
//
// Build (MinGW / Windows):
//   g++ -std=c++17 -Wall -Wextra -o test_compaction test_compaction.cpp Compaction.cpp
//
// Run:
//   ./test_compaction
//
// Exit code: 0 on all tests passing, 1 on any failure.
// ============================================================================

#include "Compaction.h"
#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <memory>
#include <cstdint>
#include <cassert>
#include <algorithm>
#include <stdexcept>

// ============================================================================
// PASS / FAIL macros
// ============================================================================

static int g_test_total   = 0;
static int g_test_passed  = 0;
static int g_test_failed  = 0;

#define ASSERT_TRUE(condition, test_name)                                       \
    do {                                                                        \
        ++g_test_total;                                                         \
        if (condition) {                                                        \
            ++g_test_passed;                                                    \
            std::cout << "  [PASS] " << (test_name) << "\n";                   \
        } else {                                                                \
            ++g_test_failed;                                                    \
            std::cout << "  [FAIL] " << (test_name)                             \
                      << "  (line " << __LINE__ << ")\n";                       \
        }                                                                       \
    } while(false)

#define ASSERT_EQ(actual, expected, test_name)                                  \
    do {                                                                        \
        ++g_test_total;                                                         \
        if ((actual) == (expected)) {                                           \
            ++g_test_passed;                                                    \
            std::cout << "  [PASS] " << (test_name) << "\n";                   \
        } else {                                                                \
            ++g_test_failed;                                                    \
            std::ostringstream _oss;                                            \
            _oss << "  [FAIL] " << (test_name)                                 \
                 << "  expected='" << (expected)                                \
                 << "'  actual='" << (actual) << "'"                            \
                 << "  (line " << __LINE__ << ")";                              \
            std::cout << _oss.str() << "\n";                                    \
        }                                                                       \
    } while(false)

// ============================================================================
// VectorSSTableReader — in-memory mock satisfying the SSTableReader interface.
//
// Backed by a std::vector<CompactedEntry> that the test populates directly.
// The entries vector MUST already be sorted in InternalKey order
// (user_key ASC, timestamp DESC) before constructing the reader.
// ============================================================================

class VectorSSTableReader : public SSTableReader {
public:
    explicit VectorSSTableReader(std::vector<CompactedEntry> entries)
        : entries_(std::move(entries)), cursor_(0) {}

    bool Valid() const override {
        return cursor_ < entries_.size();
    }

    void Next() override {
        if (cursor_ < entries_.size()) ++cursor_;
    }

    InternalKey CurrentKey() const override {
        return entries_[cursor_].key;
    }

    std::string CurrentValue() const override {
        return entries_[cursor_].value;
    }

    void SeekToFirst() override {
        cursor_ = 0;
    }

private:
    std::vector<CompactedEntry> entries_;
    size_t                      cursor_;
};

// ============================================================================
// Helper: build a CompactedEntry with a plain string value.
// ============================================================================
static CompactedEntry MakeEntry(const std::string& user_key,
                                uint64_t           timestamp,
                                const std::string& value)
{
    CompactedEntry e;
    e.key.user_key  = user_key;
    e.key.timestamp = timestamp;
    e.value         = value;
    return e;
}

// ============================================================================
// Helper: build a tombstone CompactedEntry.
// ============================================================================
static CompactedEntry MakeTombstone(const std::string& user_key,
                                    uint64_t           timestamp)
{
    return MakeEntry(user_key, timestamp, TOMBSTONE_SENTINEL);
}

// ============================================================================
// Helper: look up a key in the read-back entries vector.
//         Returns nullptr if the key is not found in the output.
// ============================================================================
static const CompactedEntry* FindEntry(const std::vector<CompactedEntry>& entries,
                                       const std::string&                  user_key)
{
    for (const auto& e : entries) {
        if (e.key.user_key == user_key) return &e;
    }
    return nullptr;
}

// ============================================================================
// RunScenario — builds 3 simulated SSTables, runs compaction, reads back the
// output and returns the merged entry list.
//
// Simulated data across three overlapping SSTables:
//
//   SSTable 0 (oldest flush):
//     "alice"  @ t=100  → "alice_v1"
//     "bob"    @ t=100  → "bob_v1"
//     "carol"  @ t=100  → "carol_v1"
//
//   SSTable 1 (mid flush — overlaps alice and bob):
//     "alice"  @ t=200  → "alice_v2"     ← newer than SSTable0's alice
//     "bob"    @ t=200  → TOMBSTONE      ← bob is deleted at t=200
//     "david"  @ t=200  → "david_v1"
//
//   SSTable 2 (newest flush — overlaps alice again):
//     "alice"  @ t=300  → "alice_v3"     ← newest of all alice versions
//     "eve"    @ t=300  → "eve_v1"
//
// Expected output (MVCC GC applied):
//   "alice"  @ t=300  → "alice_v3"      [KEEP   — newest version wins]
//   "bob"    @ t=200  → TOMBSTONE       [KEEP   — tombstone retained (not bottom level)]
//   "carol"  @ t=100  → "carol_v1"      [KEEP   — no overwrite; single version]
//   "david"  @ t=200  → "david_v1"      [KEEP   — single version]
//   "eve"    @ t=300  → "eve_v1"        [KEEP   — single version]
//
//   Dropped (stale MVCC versions):
//     "alice" @ t=200  → "alice_v2"     [DROP   — superseded by t=300]
//     "alice" @ t=100  → "alice_v1"     [DROP   — superseded by t=300]
//     "bob"   @ t=100  → "bob_v1"       [DROP   — superseded by tombstone at t=200]
//
// ============================================================================

static std::vector<CompactedEntry> RunScenario(const std::string& output_path)
{
    // ---[ SSTable 0 ]---
    std::vector<CompactedEntry> sst0 = {
        MakeEntry("alice", 100, "alice_v1"),
        MakeEntry("bob",   100, "bob_v1"),
        MakeEntry("carol", 100, "carol_v1"),
    };
    // Sort: user_key ASC, timestamp DESC
    std::sort(sst0.begin(), sst0.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    // ---[ SSTable 1 ]---
    std::vector<CompactedEntry> sst1 = {
        MakeEntry("alice",   200, "alice_v2"),
        MakeTombstone("bob", 200),
        MakeEntry("david",   200, "david_v1"),
    };
    std::sort(sst1.begin(), sst1.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    // ---[ SSTable 2 ]---
    std::vector<CompactedEntry> sst2 = {
        MakeEntry("alice", 300, "alice_v3"),
        MakeEntry("eve",   300, "eve_v1"),
    };
    std::sort(sst2.begin(), sst2.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    // Build readers
    std::vector<std::unique_ptr<SSTableReader>> readers;
    readers.push_back(std::make_unique<VectorSSTableReader>(sst0));
    readers.push_back(std::make_unique<VectorSSTableReader>(sst1));
    readers.push_back(std::make_unique<VectorSSTableReader>(sst2));

    // Run compaction (NOT bottom level → tombstones are retained)
    Compactor compactor(std::move(readers), output_path, /*bottom_level=*/false);
    CompactionResult result = compactor.Run();

    // Validate CompactionResult counters
    std::cout << "\n  [INFO] Compaction summary:\n"
              << "         entries_written    = " << result.entries_written    << "\n"
              << "         entries_dropped    = " << result.entries_dropped    << "\n"
              << "         tombstones_written = " << result.tombstones_written << "\n"
              << "         output_file        = " << result.output_file_path   << "\n\n";

    // Read the output SSTable back from disk
    return sstable_io::ReadSSTable(output_path);
}

// ============================================================================
// RunBottomLevelScenario — same input but with purge_tombstones = true.
//
// Expected output:
//   "alice"  @ t=300  → "alice_v3"      [KEEP]
//   "carol"  @ t=100  → "carol_v1"      [KEEP]
//   "david"  @ t=200  → "david_v1"      [KEEP]
//   "eve"    @ t=300  → "eve_v1"        [KEEP]
//
//   Dropped:
//     "alice" @ t=200, t=100             [stale MVCC]
//     "bob"   @ t=200 TOMBSTONE          [bottom-level purge]
//     "bob"   @ t=100                    [stale MVCC]
// ============================================================================
static std::vector<CompactedEntry> RunBottomLevelScenario(const std::string& output_path)
{
    std::vector<CompactedEntry> sst0 = {
        MakeEntry("alice", 100, "alice_v1"),
        MakeEntry("bob",   100, "bob_v1"),
        MakeEntry("carol", 100, "carol_v1"),
    };
    std::sort(sst0.begin(), sst0.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    std::vector<CompactedEntry> sst1 = {
        MakeEntry("alice",   200, "alice_v2"),
        MakeTombstone("bob", 200),
        MakeEntry("david",   200, "david_v1"),
    };
    std::sort(sst1.begin(), sst1.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    std::vector<CompactedEntry> sst2 = {
        MakeEntry("alice", 300, "alice_v3"),
        MakeEntry("eve",   300, "eve_v1"),
    };
    std::sort(sst2.begin(), sst2.end(), [](const CompactedEntry& a, const CompactedEntry& b){
        return a.key < b.key;
    });

    std::vector<std::unique_ptr<SSTableReader>> readers;
    readers.push_back(std::make_unique<VectorSSTableReader>(sst0));
    readers.push_back(std::make_unique<VectorSSTableReader>(sst1));
    readers.push_back(std::make_unique<VectorSSTableReader>(sst2));

    // Bottom level: tombstones are purged
    Compactor compactor(std::move(readers), output_path, /*bottom_level=*/true);
    CompactionResult result = compactor.Run();

    std::cout << "\n  [INFO] Bottom-level compaction summary:\n"
              << "         entries_written    = " << result.entries_written    << "\n"
              << "         entries_dropped    = " << result.entries_dropped    << "\n"
              << "         tombstones_written = " << result.tombstones_written << "\n"
              << "         output_file        = " << result.output_file_path   << "\n\n";

    return sstable_io::ReadSSTable(output_path);
}

// ============================================================================
// Test suites
// ============================================================================

// ---------------------------------------------------------------------------
// Suite 1: Standard compaction (non-bottom level)
// ---------------------------------------------------------------------------
static void TestStandardCompaction() {
    std::cout << "=== Suite 1: Standard Compaction (MVCC + Tombstone Retention) ===\n";

    const std::string out = "test_compacted_standard.sst";
    std::vector<CompactedEntry> entries;

    try {
        entries = RunScenario(out);
    } catch (const std::exception& ex) {
        std::cout << "  [FAIL] Exception during RunScenario: " << ex.what() << "\n";
        ++g_test_failed;
        ++g_test_total;
        return;
    }

    // -----------------------------------------------------------------------
    // T1: Correct number of output entries (5 keys survive).
    // -----------------------------------------------------------------------
    ASSERT_EQ(entries.size(), static_cast<size_t>(5),
              "T1: output contains exactly 5 surviving entries");

    // -----------------------------------------------------------------------
    // T2: "alice" is present with the NEWEST version (t=300, value="alice_v3").
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "alice");
        ASSERT_TRUE(e != nullptr,
                    "T2a: 'alice' is present in output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(300),
                      "T2b: 'alice' has timestamp 300 (newest version wins)");
            ASSERT_EQ(e->value, std::string("alice_v3"),
                      "T2c: 'alice' has value 'alice_v3'");
        }
    }

    // -----------------------------------------------------------------------
    // T3: Stale "alice" versions (t=200, t=100) are NOT present.
    //     Since compaction GC removes old versions, the output should only
    //     have one entry per user_key.
    // -----------------------------------------------------------------------
    {
        size_t alice_count = 0;
        for (const auto& e : entries) {
            if (e.key.user_key == "alice") ++alice_count;
        }
        ASSERT_EQ(alice_count, static_cast<size_t>(1),
                  "T3: exactly one 'alice' entry in output (stale versions GC'd)");
    }

    // -----------------------------------------------------------------------
    // T4: "bob" is a tombstone at t=200 (deletion marker retained).
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "bob");
        ASSERT_TRUE(e != nullptr,
                    "T4a: 'bob' is present as a tombstone in output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(200),
                      "T4b: 'bob' tombstone has timestamp 200");
            ASSERT_TRUE(e->IsTombstone(),
                        "T4c: 'bob' entry is correctly identified as a tombstone");
        }
    }

    // -----------------------------------------------------------------------
    // T5: Old "bob_v1" (t=100) is NOT present — superseded by tombstone.
    // -----------------------------------------------------------------------
    {
        size_t bob_count = 0;
        for (const auto& e : entries) {
            if (e.key.user_key == "bob") ++bob_count;
        }
        ASSERT_EQ(bob_count, static_cast<size_t>(1),
                  "T5: exactly one 'bob' entry (old bob_v1 purged by tombstone)");
    }

    // -----------------------------------------------------------------------
    // T6: "carol" is present with its only version (t=100, value="carol_v1").
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "carol");
        ASSERT_TRUE(e != nullptr,
                    "T6a: 'carol' is present in output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(100),
                      "T6b: 'carol' has timestamp 100");
            ASSERT_EQ(e->value, std::string("carol_v1"),
                      "T6c: 'carol' has value 'carol_v1'");
        }
    }

    // -----------------------------------------------------------------------
    // T7: "david" is present (t=200, value="david_v1").
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "david");
        ASSERT_TRUE(e != nullptr,
                    "T7a: 'david' is present in output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(200),
                      "T7b: 'david' has timestamp 200");
            ASSERT_EQ(e->value, std::string("david_v1"),
                      "T7c: 'david' has value 'david_v1'");
        }
    }

    // -----------------------------------------------------------------------
    // T8: "eve" is present (t=300, value="eve_v1").
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "eve");
        ASSERT_TRUE(e != nullptr,
                    "T8a: 'eve' is present in output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(300),
                      "T8b: 'eve' has timestamp 300");
            ASSERT_EQ(e->value, std::string("eve_v1"),
                      "T8c: 'eve' has value 'eve_v1'");
        }
    }

    // -----------------------------------------------------------------------
    // T9: Output is sorted in InternalKey order (user_key ASC).
    // -----------------------------------------------------------------------
    {
        bool sorted = true;
        for (size_t i = 1; i < entries.size(); ++i) {
            if (!(entries[i-1].key < entries[i].key) &&
                entries[i-1].key.user_key == entries[i].key.user_key) {
                // Duplicate user_key in output — GC failed
                sorted = false;
                break;
            }
            if (entries[i].key.user_key < entries[i-1].key.user_key) {
                sorted = false;
                break;
            }
        }
        ASSERT_TRUE(sorted, "T9: output entries are sorted by user_key ASC");
    }

    std::cout << "\n";
}

// ---------------------------------------------------------------------------
// Suite 2: Bottom-level compaction (tombstones purged)
// ---------------------------------------------------------------------------
static void TestBottomLevelCompaction() {
    std::cout << "=== Suite 2: Bottom-Level Compaction (Tombstone Purge) ===\n";

    const std::string out = "test_compacted_bottomlevel.sst";
    std::vector<CompactedEntry> entries;

    try {
        entries = RunBottomLevelScenario(out);
    } catch (const std::exception& ex) {
        std::cout << "  [FAIL] Exception during RunBottomLevelScenario: "
                  << ex.what() << "\n";
        ++g_test_failed;
        ++g_test_total;
        return;
    }

    // -----------------------------------------------------------------------
    // T10: 4 keys survive (bob's tombstone is also purged at bottom level).
    // -----------------------------------------------------------------------
    ASSERT_EQ(entries.size(), static_cast<size_t>(4),
              "T10: output has 4 entries (tombstone for 'bob' purged at bottom level)");

    // -----------------------------------------------------------------------
    // T11: "bob" is completely absent — tombstone purged.
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "bob");
        ASSERT_TRUE(e == nullptr,
                    "T11: 'bob' is absent from bottom-level output (tombstone purged)");
    }

    // -----------------------------------------------------------------------
    // T12: "alice" still wins with t=300.
    // -----------------------------------------------------------------------
    {
        const auto* e = FindEntry(entries, "alice");
        ASSERT_TRUE(e != nullptr,
                    "T12a: 'alice' is present in bottom-level output");
        if (e) {
            ASSERT_EQ(e->key.timestamp, static_cast<uint64_t>(300),
                      "T12b: 'alice' has timestamp 300 in bottom-level output");
        }
    }

    // -----------------------------------------------------------------------
    // T13: No tombstones in the output.
    // -----------------------------------------------------------------------
    {
        bool has_tombstone = false;
        for (const auto& e : entries) {
            if (e.IsTombstone()) { has_tombstone = true; break; }
        }
        ASSERT_TRUE(!has_tombstone,
                    "T13: no tombstones present in bottom-level output");
    }

    std::cout << "\n";
}

// ---------------------------------------------------------------------------
// Suite 3: SSTable I/O round-trip
// ---------------------------------------------------------------------------
static void TestSSTableRoundTrip() {
    std::cout << "=== Suite 3: SSTable Binary I/O Round-Trip ===\n";

    const std::string path = "test_roundtrip.sst";

    std::vector<CompactedEntry> original = {
        MakeEntry("key1", 999,  "value_alpha"),
        MakeEntry("key2", 1000, "value_beta"),
        MakeTombstone("key3", 500),
        // Value containing embedded null and special bytes
        MakeEntry("key4", 42, std::string("bi\x00na\xFFry", 8)),
    };

    // Write
    try {
        sstable_io::WriteSSTable(path, original);
    } catch (const std::exception& ex) {
        std::cout << "  [FAIL] WriteSSTable threw: " << ex.what() << "\n";
        ++g_test_failed;
        ++g_test_total;
        return;
    }

    // Read back
    std::vector<CompactedEntry> recovered;
    try {
        recovered = sstable_io::ReadSSTable(path);
    } catch (const std::exception& ex) {
        std::cout << "  [FAIL] ReadSSTable threw: " << ex.what() << "\n";
        ++g_test_failed;
        ++g_test_total;
        return;
    }

    ASSERT_EQ(recovered.size(), original.size(),
              "T14: recovered entry count matches original");

    for (size_t i = 0; i < std::min(original.size(), recovered.size()); ++i) {
        const auto& o = original[i];
        const auto& r = recovered[i];

        std::string label = "T15." + std::to_string(i) + ": entry[" +
                            std::to_string(i) + "] ";

        ASSERT_EQ(r.key.user_key,  o.key.user_key,  label + "user_key");
        ASSERT_EQ(r.key.timestamp, o.key.timestamp,  label + "timestamp");
        ASSERT_EQ(r.value,         o.value,           label + "value");
    }

    std::cout << "\n";
}

// ---------------------------------------------------------------------------
// Suite 4: Edge cases
// ---------------------------------------------------------------------------
static void TestEdgeCases() {
    std::cout << "=== Suite 4: Edge Cases ===\n";

    // -- E1: Single reader, single entry --
    {
        std::vector<CompactedEntry> sst = { MakeEntry("only", 1, "v") };
        std::vector<std::unique_ptr<SSTableReader>> readers;
        readers.push_back(std::make_unique<VectorSSTableReader>(sst));

        Compactor c(std::move(readers), "test_edge_single.sst");
        CompactionResult r = c.Run();
        ASSERT_EQ(r.entries_written, static_cast<uint64_t>(1),
                  "E1a: single-entry compaction writes 1 entry");
        ASSERT_EQ(r.entries_dropped, static_cast<uint64_t>(0),
                  "E1b: single-entry compaction drops 0 entries");

        auto out = sstable_io::ReadSSTable("test_edge_single.sst");
        ASSERT_EQ(out.size(), static_cast<size_t>(1), "E1c: output file has 1 entry");
    }

    // -- E2: All versions of a key in one reader --
    {
        // Three timestamps for the same key in one SSTable
        std::vector<CompactedEntry> sst = {
            MakeEntry("x", 300, "newest"),
            MakeEntry("x", 200, "mid"),
            MakeEntry("x", 100, "oldest"),
        };
        // Already sorted (same user_key, timestamps 300>200>100 = DESC order
        // from InternalKey ordering)
        std::vector<std::unique_ptr<SSTableReader>> readers;
        readers.push_back(std::make_unique<VectorSSTableReader>(sst));

        Compactor c(std::move(readers), "test_edge_same_key.sst");
        CompactionResult r = c.Run();
        ASSERT_EQ(r.entries_written, static_cast<uint64_t>(1),
                  "E2a: 3 versions → 1 written");
        ASSERT_EQ(r.entries_dropped, static_cast<uint64_t>(2),
                  "E2b: 3 versions → 2 dropped");

        auto out = sstable_io::ReadSSTable("test_edge_same_key.sst");
        ASSERT_EQ(out.size(), static_cast<size_t>(1), "E2c: output has 1 entry");
        if (!out.empty()) {
            ASSERT_EQ(out[0].key.timestamp, static_cast<uint64_t>(300),
                      "E2d: surviving entry has timestamp 300");
            ASSERT_EQ(out[0].value, std::string("newest"),
                      "E2e: surviving entry has value 'newest'");
        }
    }

    // -- E3: Tombstone at the newest position, all older versions gone --
    {
        std::vector<CompactedEntry> sst = {
            MakeTombstone("ghost", 500),  // newest is tombstone
            MakeEntry("ghost", 400, "old1"),
            MakeEntry("ghost", 300, "old2"),
        };
        std::vector<std::unique_ptr<SSTableReader>> readers;
        readers.push_back(std::make_unique<VectorSSTableReader>(sst));

        Compactor c(std::move(readers), "test_edge_tombstone.sst", /*bottom=*/false);
        CompactionResult r = c.Run();
        ASSERT_EQ(r.entries_written,    static_cast<uint64_t>(1),
                  "E3a: tombstone is the only written entry");
        ASSERT_EQ(r.tombstones_written, static_cast<uint64_t>(1),
                  "E3b: tombstones_written counter == 1");
        ASSERT_EQ(r.entries_dropped,    static_cast<uint64_t>(2),
                  "E3c: 2 stale data versions dropped");

        auto out = sstable_io::ReadSSTable("test_edge_tombstone.sst");
        ASSERT_EQ(out.size(), static_cast<size_t>(1), "E3d: output has 1 tombstone entry");
        if (!out.empty()) {
            ASSERT_TRUE(out[0].IsTombstone(),
                        "E3e: surviving entry is a tombstone");
        }
    }

    // -- E4: uint64_t timestamp boundary (max value) --
    {
        constexpr uint64_t MAX_TS = UINT64_MAX;
        std::vector<CompactedEntry> sst = {
            MakeEntry("maxkey", MAX_TS, "max_version"),
        };
        std::vector<std::unique_ptr<SSTableReader>> readers;
        readers.push_back(std::make_unique<VectorSSTableReader>(sst));

        Compactor c(std::move(readers), "test_edge_maxts.sst");
        auto result = sstable_io::ReadSSTable((c.Run(), "test_edge_maxts.sst"));
        ASSERT_TRUE(!result.empty(), "E4a: max-timestamp entry survives compaction");
        if (!result.empty()) {
            ASSERT_EQ(result[0].key.timestamp, MAX_TS,
                      "E4b: max uint64_t timestamp preserved exactly");
        }
    }

    std::cout << "\n";
}

// ============================================================================
// main
// ============================================================================
int main() {
    std::cout << "====================================================\n";
    std::cout << " GraphLSM Phase 1d — Compaction Test Suite\n";
    std::cout << "====================================================\n\n";

    TestSSTableRoundTrip();
    TestStandardCompaction();
    TestBottomLevelCompaction();
    TestEdgeCases();

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    std::cout << "====================================================\n";
    std::cout << " Results: "
              << g_test_passed << " / " << g_test_total << " tests passed";
    if (g_test_failed > 0) {
        std::cout << "  (" << g_test_failed << " FAILED)";
    }
    std::cout << "\n";
    std::cout << "====================================================\n";

    return (g_test_failed == 0) ? 0 : 1;
}
