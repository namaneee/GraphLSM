/**
 * GraphLSM — test_sstable.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * Test suite for Phase 1C: BloomFilter, SSTableWriter, SSTableReader,
 * and the FlushMemtableToSSTable flush pipeline.
 *
 * Verified properties:
 *   • Bloom filter zero-false-negative guarantee (absolute)
 *   • Bloom filter FPR within expected bounds (~0.82% at 10 bits/key)
 *   • BloomFilter Serialise → FromBytes round-trip
 *   • SSTable write + open + integrity (magic, footer, block offsets)
 *   • MVCC snapshot isolation inside the SSTable layer
 *   • Tombstone propagation through the flush pipeline
 *   • Sparse index entry count matches analytical prediction
 *   • Binary search: first entry in first block (direct hit)
 *   • Binary search: mid-block entries (linear scan within block)
 *   • Binary search: last entry in last block (longest scan)
 *   • Binary search: exact block-boundary keys
 *   • GetAllEntries returns all records in strict InternalKey order
 *   • End-to-end FlushMemtableToSSTable with realistic graph workload
 *   • Large SSTable (500 keys × 2 versions = 1,000 records)
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "BloomFilter.h"
#include "Memtable.h"
#include "SSTable.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace graphlsm;
namespace fs = std::filesystem;

// ─── Test harness ─────────────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_TRUE(expr)                                                      \
    do {                                                                       \
        if (!(expr)) {                                                         \
            std::cerr << "  FAIL  " << __FILE__ << ":" << __LINE__            \
                      << "  ->  " << #expr << "\n";                           \
            ++g_fail;                                                          \
        } else {                                                               \
            ++g_pass;                                                          \
        }                                                                      \
    } while (false)

#define EXPECT_EQ(a, b)    EXPECT_TRUE((a) == (b))
#define EXPECT_FALSE(expr) EXPECT_TRUE(!(expr))

// ─── Helpers ──────────────────────────────────────────────────────────────────

// Zero-padded keys ensure lexicographic order == numeric order.
// "key:00003" < "key:00012" (correct), unlike bare "key:3" > "key:12" (wrong).
static std::string PaddedKey(int i)
{
    std::ostringstream ss;
    ss << "key:" << std::setw(5) << std::setfill('0') << i;
    return ss.str();
}

static std::string PaddedVal(int i)
{
    std::ostringstream ss;
    ss << "val:" << std::setw(5) << std::setfill('0') << i;
    return ss.str();
}

// RAII temp .sst file — removed on destruction even if the test throws.
struct TempSst {
    fs::path path;
    explicit TempSst(const std::string& tag)
        : path(fs::temp_directory_path() /
               ("graphlsm_test_" + tag + ".sst"))
    {
        fs::remove(path);   // start clean in case a prior run left debris
    }
    ~TempSst() { fs::remove(path); }
};

// Build the canonical 20-key, sparsity-4 SSTable used by binary-search tests.
//
// Layout produced (20 unique keys, 1 version each, sparsity = 4):
//
//   Record  0 : key:00000  ->  index entry 0  (Block 0 start)
//   Record  1 : key:00001
//   Record  2 : key:00002
//   Record  3 : key:00003
//   Record  4 : key:00004  ->  index entry 1  (Block 1 start)
//   Record  5 : key:00005
//   Record  6 : key:00006
//   Record  7 : key:00007
//   Record  8 : key:00008  ->  index entry 2  (Block 2 start)
//   ...
//   Record 12 : key:00012  ->  index entry 3  (Block 3 start)
//   ...
//   Record 16 : key:00016  ->  index entry 4  (Block 4 start)
//   ...
//   Record 19 : key:00019  (last record)
//
//   Total index entries: 5
//
static std::unique_ptr<SSTableReader> MakeSparseSST(const fs::path& path)
{
    Memtable m;
    for (int i = 0; i < 20; ++i)
        m.Put(PaddedKey(i), PaddedVal(i), 1000ULL);
    FlushMemtableToSSTable(m, path, /*bloom_bits_per_key=*/10, /*index_sparsity=*/4);
    return SSTableReader::Open(path);
}

// ─────────────────────────────────────────────────────────────────────────────
// Section 1 — BloomFilter
// ─────────────────────────────────────────────────────────────────────────────

void test_bloom_zero_false_negatives()
{
    std::cout << "\n[1] BloomFilter -- zero false negatives (1,000 keys)\n";

    BloomFilter f(1000);
    for (int i = 0; i < 1000; ++i)
        f.Add(PaddedKey(i));

    // Absolute guarantee: every added key must return true, no exceptions.
    int misses = 0;
    for (int i = 0; i < 1000; ++i)
        if (!f.MayContain(PaddedKey(i))) ++misses;

    EXPECT_EQ(misses, 0);
}

void test_bloom_fpr_sanity()
{
    std::cout << "\n[2] BloomFilter -- FPR sanity (< 5% false positives on 10,000 absent keys)\n";

    BloomFilter f(1000);   // sized for 1,000 unique keys
    for (int i = 0; i < 1000; ++i)
        f.Add("present:" + std::to_string(i));

    int false_positives = 0;
    for (int i = 0; i < 10000; ++i)
        if (f.MayContain("absent:" + std::to_string(i)))
            ++false_positives;

    // Theoretical FPR at 10 bits/key, k=7 is ~0.82%.
    // Allowing up to 5% (500/10,000) as an extremely conservative bound —
    // this test should statistically never flake.
    EXPECT_TRUE(false_positives < 500);
    std::cout << "    FP count: " << false_positives
              << " / 10,000  (" << (false_positives / 100.0) << "%)\n";
}

void test_bloom_serialise_roundtrip()
{
    std::cout << "\n[3] BloomFilter -- Serialise -> FromBytes round-trip\n";

    BloomFilter original(200);
    for (int i = 0; i < 200; ++i)
        original.Add("node:" + std::to_string(i));

    const auto bytes = original.Serialise();
    // Minimum valid serialisation: 8 (num_bits) + 4 (k) + >=1 (bit array).
    EXPECT_TRUE(bytes.size() >= 13u);

    const BloomFilter restored = BloomFilter::FromBytes(bytes.data(), bytes.size());
    EXPECT_EQ(original.NumBits(),    restored.NumBits());
    EXPECT_EQ(original.NumHashFns(), restored.NumHashFns());

    // Every key added to original must be found in restored — zero false negatives.
    int misses = 0;
    for (int i = 0; i < 200; ++i)
        if (!restored.MayContain("node:" + std::to_string(i))) ++misses;
    EXPECT_EQ(misses, 0);

    // Membership verdict for an absent key must be identical before and after
    // round-tripping (the bit array is preserved exactly).
    EXPECT_EQ(original.MayContain("surely_absent_key_xyz_42"),
              restored.MayContain("surely_absent_key_xyz_42"));
}

void test_bloom_empty_filter_all_false()
{
    std::cout << "\n[4] BloomFilter -- zero keys added -> MayContain always returns false\n";

    BloomFilter f(0);   // no keys ever added; all bits remain zero
    int false_positives = 0;
    for (int i = 0; i < 1000; ++i)
        if (f.MayContain("any_key_" + std::to_string(i)))
            ++false_positives;

    // All bits zero -> first GetBit probe is 0 -> MayContain returns false
    // immediately for every query, without exception.
    EXPECT_EQ(false_positives, 0);
}

void test_bloom_varying_densities_no_false_negatives()
{
    std::cout << "\n[5] BloomFilter -- varying bit densities all maintain zero-FN guarantee\n";

    for (int bpk : {6, 8, 10, 12, 16}) {
        BloomFilter f(300, bpk);
        for (int i = 0; i < 300; ++i)
            f.Add("k:" + std::to_string(i));

        int misses = 0;
        for (int i = 0; i < 300; ++i)
            if (!f.MayContain("k:" + std::to_string(i))) ++misses;

        EXPECT_EQ(misses, 0);   // zero false negatives at every density
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Section 2 — SSTable core correctness
// ─────────────────────────────────────────────────────────────────────────────

void test_sstable_empty_flush()
{
    std::cout << "\n[6] SSTable -- empty Memtable flush produces a valid, readable file\n";
    TempSst t("empty");

    Memtable m;
    const uint64_t file_sz = FlushMemtableToSSTable(m, t.path);

    // File must exist and its on-disk size must match the reported size.
    EXPECT_TRUE(fs::exists(t.path));
    EXPECT_EQ(fs::file_size(t.path), static_cast<std::uintmax_t>(file_sz));
    // Even an empty SSTable carries the 40-byte footer.
    EXPECT_TRUE(file_sz >= 40u);

    auto reader = SSTableReader::Open(t.path);

    EXPECT_EQ(reader->NumIndexEntries(),   0u);
    EXPECT_EQ(reader->DataBlockSizeBytes(), 0u);
    EXPECT_EQ(reader->GetAllEntries().size(), 0u);

    // Bloom filter has all bits zero -> MayContain always false.
    EXPECT_FALSE(reader->MayContain("anything"));
    EXPECT_FALSE(reader->Get("anything", 9999ULL).has_value());
}

void test_sstable_single_entry_write_read()
{
    std::cout << "\n[7] SSTable -- single entry: write, flush, read back\n";
    TempSst t("single");

    Memtable m;
    m.Put("node:alpha", "value_alpha", 500ULL);
    FlushMemtableToSSTable(m, t.path);

    auto reader = SSTableReader::Open(t.path);

    // Bloom must recognise the key.
    EXPECT_TRUE(reader->MayContain("node:alpha"));

    // Exact timestamp read.
    auto v = reader->Get("node:alpha", 500ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, "value_alpha");

    // Any timestamp >= 500 returns the same value.
    EXPECT_EQ(*reader->Get("node:alpha", 999999ULL), "value_alpha");

    // Timestamp strictly before the write -> nothing visible yet.
    EXPECT_FALSE(reader->Get("node:alpha", 499ULL).has_value());

    // Completely absent key.
    EXPECT_FALSE(reader->Get("node:beta", 9999ULL).has_value());
}

void test_sstable_mvcc_snapshot_reads()
{
    std::cout << "\n[8] SSTable -- MVCC: snapshot isolation across three versions of one key\n";
    TempSst t("mvcc");

    Memtable m;
    m.Put("edge:A->B", "weight:1.0", 100ULL);
    m.Put("edge:A->B", "weight:2.5", 200ULL);
    m.Put("edge:A->B", "weight:0.5", 300ULL);
    m.Put("edge:B->C", "weight:3.0", 150ULL);   // independent key

    FlushMemtableToSSTable(m, t.path);
    auto reader = SSTableReader::Open(t.path);

    // Snapshot reads at every epoch for edge:A->B.
    EXPECT_FALSE(reader->Get("edge:A->B",  50ULL).has_value());          // pre-creation
    EXPECT_EQ(*reader->Get("edge:A->B", 100ULL), "weight:1.0");          // v1 exact
    EXPECT_EQ(*reader->Get("edge:A->B", 150ULL), "weight:1.0");          // between v1 and v2
    EXPECT_EQ(*reader->Get("edge:A->B", 200ULL), "weight:2.5");          // v2 exact
    EXPECT_EQ(*reader->Get("edge:A->B", 299ULL), "weight:2.5");          // between v2 and v3
    EXPECT_EQ(*reader->Get("edge:A->B", 300ULL), "weight:0.5");          // v3 exact
    EXPECT_EQ(*reader->Get("edge:A->B", UINT64_MAX - 1), "weight:0.5");  // far future

    // edge:B->C is completely independent.
    EXPECT_FALSE(reader->Get("edge:B->C", 149ULL).has_value());
    EXPECT_EQ(*reader->Get("edge:B->C", 150ULL), "weight:3.0");
}

void test_sstable_tombstone_propagation()
{
    std::cout << "\n[9] SSTable -- tombstone: delete is flushed and respected by reader\n";
    TempSst t("tombstone");

    Memtable m;
    m.Put("node:X",  "alive",   100ULL);   // created
    m.Delete("node:X",          200ULL);   // deleted -> tombstone
    m.Put("node:X",  "reborn",  300ULL);   // re-created
    m.Put("node:Y",  "present", 100ULL);   // unrelated neighbour

    FlushMemtableToSSTable(m, t.path);
    auto reader = SSTableReader::Open(t.path);

    EXPECT_FALSE(reader->Get("node:X",  50ULL).has_value());  // before creation
    EXPECT_EQ(*reader->Get("node:X", 100ULL), "alive");        // v1 alive
    EXPECT_EQ(*reader->Get("node:X", 199ULL), "alive");        // still alive
    EXPECT_FALSE(reader->Get("node:X", 200ULL).has_value());  // at tombstone
    EXPECT_FALSE(reader->Get("node:X", 250ULL).has_value());  // still dead
    EXPECT_EQ(*reader->Get("node:X", 300ULL), "reborn");       // resurrected

    // node:Y unaffected by node:X's lifecycle.
    EXPECT_EQ(*reader->Get("node:Y", 100ULL), "present");
}

void test_sstable_get_all_entries_sorted_order()
{
    std::cout << "\n[10] SSTable -- GetAllEntries returns all records in (user_key ASC, ts DESC) order\n";
    TempSst t("getall");

    // 3 user-keys * 2 versions + 1 extra tombstone = 6 records on disk.
    Memtable m;
    m.Put("aaa", "v2", 200ULL);
    m.Put("aaa", "v1", 100ULL);
    m.Put("bbb", "v2", 200ULL);
    m.Put("bbb", "v1", 100ULL);
    m.Put("ccc", "v1", 100ULL);
    m.Delete("ccc",     200ULL);   // tombstone at ts=200

    FlushMemtableToSSTable(m, t.path);
    auto reader  = SSTableReader::Open(t.path);
    auto entries = reader->GetAllEntries();

    EXPECT_EQ(entries.size(), 6u);

    // (aaa, 200) sorts before (aaa, 100) because timestamps are DESC.
    EXPECT_EQ(entries[0].key.user_key,  "aaa");
    EXPECT_EQ(entries[0].key.timestamp, 200ULL);
    EXPECT_FALSE(entries[0].is_tombstone);

    EXPECT_EQ(entries[1].key.user_key,  "aaa");
    EXPECT_EQ(entries[1].key.timestamp, 100ULL);
    EXPECT_FALSE(entries[1].is_tombstone);

    EXPECT_EQ(entries[2].key.user_key,  "bbb");
    EXPECT_EQ(entries[2].key.timestamp, 200ULL);

    EXPECT_EQ(entries[3].key.user_key,  "bbb");
    EXPECT_EQ(entries[3].key.timestamp, 100ULL);

    // Tombstone at ts=200 sorts BEFORE the live entry at ts=100 (DESC).
    EXPECT_EQ(entries[4].key.user_key,  "ccc");
    EXPECT_EQ(entries[4].key.timestamp, 200ULL);
    EXPECT_TRUE(entries[4].is_tombstone);

    EXPECT_EQ(entries[5].key.user_key,  "ccc");
    EXPECT_EQ(entries[5].key.timestamp, 100ULL);
    EXPECT_FALSE(entries[5].is_tombstone);
}

void test_sstable_bloom_blocks_absent_keys()
{
    std::cout << "\n[11] SSTable -- bloom: 0 FN on present keys, >90% rejection of absent keys\n";
    TempSst t("bloom_gate");

    Memtable m;
    for (int i = 0; i < 50; ++i)
        m.Put("present:" + std::to_string(i), "v", 1ULL);
    FlushMemtableToSSTable(m, t.path);

    auto reader = SSTableReader::Open(t.path);

    // All 50 present keys must be findable via both MayContain and Get.
    int bloom_miss = 0, get_miss = 0;
    for (int i = 0; i < 50; ++i) {
        const auto k = "present:" + std::to_string(i);
        if (!reader->MayContain(k))            ++bloom_miss;
        if (!reader->Get(k, 1ULL).has_value()) ++get_miss;
    }
    EXPECT_EQ(bloom_miss, 0);   // absolute: zero bloom false negatives
    EXPECT_EQ(get_miss,   0);   // absolute: zero Get false negatives

    // Probe 1,000 absent keys and count correct rejections.
    int bloom_rejects = 0;
    for (int i = 0; i < 1000; ++i)
        if (!reader->MayContain("absent:" + std::to_string(i)))
            ++bloom_rejects;

    // At 10 bits/key and k=7 the FPR is ~0.82%, so ~992/1000 should be
    // correctly rejected.  Requiring >= 90% (900/1000) is very conservative.
    EXPECT_TRUE(bloom_rejects >= 900);
    std::cout << "    bloom correctly rejected: " << bloom_rejects << " / 1,000 absent keys\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// Section 3 — Sparse Index & Binary Search
// ─────────────────────────────────────────────────────────────────────────────

void test_sstable_sparse_index_entry_count()
{
    std::cout << "\n[12] SSTable -- sparse index: 20 records / sparsity 4 -> 5 index entries\n";
    TempSst t("idx_count");

    // Analytical derivation:
    //   index entry is created when (records_added_ % sparsity == 0)
    //   records_added_ values that trigger: 0, 4, 8, 12, 16  ->  5 entries
    auto reader = MakeSparseSST(t.path);
    EXPECT_EQ(reader->NumIndexEntries(), 5u);

    // While we're here, confirm every key is readable end-to-end.
    for (int i = 0; i < 20; ++i) {
        auto v = reader->Get(PaddedKey(i), 1000ULL);
        EXPECT_TRUE(v.has_value());
        EXPECT_EQ(*v, PaddedVal(i));
    }
}

void test_sstable_binary_search_first_block_first_entry()
{
    std::cout << "\n[13] SSTable -- binary search: first entry in first block (direct hit, no scan)\n";
    TempSst t("bs_first");
    auto reader = MakeSparseSST(t.path);

    // "key:00000" is record 0.
    // upper_bound("key:00000") finds index entry for "key:00004" (first entry
    // strictly greater), so we step back to index entry 0 ("key:00000") and
    // seek.  The very first record read is the answer.
    auto v = reader->Get(PaddedKey(0), 1000ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, PaddedVal(0));
}

void test_sstable_binary_search_mid_block_entries()
{
    std::cout << "\n[14] SSTable -- binary search: mid-block lookups scan within the correct block\n";
    TempSst t("bs_mid");
    auto reader = MakeSparseSST(t.path);

    // Block 0 (index -> "key:00000"): records 0..3.
    // Lookup of key 2 -> seek to block 0, scan past keys 0 and 1.
    auto v2 = reader->Get(PaddedKey(2), 1000ULL);
    EXPECT_TRUE(v2.has_value());
    EXPECT_EQ(*v2, PaddedVal(2));

    // Block 1 (index -> "key:00004"): records 4..7.
    // Lookup of key 6 -> seek to block 1, scan past keys 4 and 5.
    auto v6 = reader->Get(PaddedKey(6), 1000ULL);
    EXPECT_TRUE(v6.has_value());
    EXPECT_EQ(*v6, PaddedVal(6));

    // Block 3 (index -> "key:00012"): records 12..15.
    // Lookup of key 14 -> seek to block 3, scan past keys 12 and 13.
    auto v14 = reader->Get(PaddedKey(14), 1000ULL);
    EXPECT_TRUE(v14.has_value());
    EXPECT_EQ(*v14, PaddedVal(14));
}

void test_sstable_binary_search_last_entry_in_last_block()
{
    std::cout << "\n[15] SSTable -- binary search: last entry in the last block (longest scan)\n";
    TempSst t("bs_last");
    auto reader = MakeSparseSST(t.path);

    // Block 4 (index -> "key:00016"): records 16..19.
    // Lookup of key 19 -> seek to block 4, scan past keys 16, 17, 18.
    // This is the maximum scan length for sparsity=4.
    auto v = reader->Get(PaddedKey(19), 1000ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, PaddedVal(19));
}

void test_sstable_binary_search_exact_block_boundaries()
{
    std::cout << "\n[16] SSTable -- binary search: keys at exact block boundaries\n";
    TempSst t("bs_boundary");
    auto reader = MakeSparseSST(t.path);

    // Keys 0, 4, 8, 12, 16 are the FIRST record of their respective blocks.
    // upper_bound("key:0000N") returns the index entry for the NEXT block,
    // so stepping back lands on the correct block entry, and the first record
    // read after seeking IS the target — no scanning needed.
    for (int boundary : {0, 4, 8, 12, 16}) {
        auto v = reader->Get(PaddedKey(boundary), 1000ULL);
        EXPECT_TRUE(v.has_value());
        EXPECT_EQ(*v, PaddedVal(boundary));
    }

    // Absent key that sorts BEFORE all keys: upper_bound returns begin(),
    // step-back cannot proceed -> return nullopt immediately (no I/O).
    EXPECT_FALSE(reader->Get("aaa_before_everything", 1000ULL).has_value());

    // Absent key that sorts AFTER all keys: upper_bound returns end(),
    // step back to last block, scan to data block boundary, nothing matches.
    EXPECT_FALSE(reader->Get("zzz_after_everything", 1000ULL).has_value());
}

// ─────────────────────────────────────────────────────────────────────────────
// Section 4 — End-to-end pipeline
// ─────────────────────────────────────────────────────────────────────────────

void test_sstable_flush_pipeline_graph_workload()
{
    std::cout << "\n[17] SSTable -- FlushMemtableToSSTable: realistic graph MVCC workload\n";
    TempSst t("pipeline");

    // Simulate a real graph workload across three timestamps:
    //   t=100: create nodes 1, 2, 3
    //   t=200: update node:1, delete node:2
    //   t=300: resurrect node:2, create node:4
    Memtable m;
    m.Put("node:1", "label:Alice",   100ULL);
    m.Put("node:2", "label:Bob",     100ULL);
    m.Put("node:3", "label:Charlie", 100ULL);
    m.Put("node:1", "label:AliceV2", 200ULL);
    m.Delete("node:2",               200ULL);
    m.Put("node:2", "label:BobV2",   300ULL);
    m.Put("node:4", "label:Dave",    300ULL);

    const uint64_t file_sz = FlushMemtableToSSTable(m, t.path);
    EXPECT_TRUE(file_sz > 40u);   // non-trivial content beyond just the footer

    auto reader = SSTableReader::Open(t.path);

    // Snapshot at t=50: nothing visible.
    EXPECT_FALSE(reader->Get("node:1", 50ULL).has_value());
    EXPECT_FALSE(reader->Get("node:4", 50ULL).has_value());

    // Snapshot at t=100: initial graph state.
    EXPECT_EQ(*reader->Get("node:1", 100ULL), "label:Alice");
    EXPECT_EQ(*reader->Get("node:2", 100ULL), "label:Bob");
    EXPECT_EQ(*reader->Get("node:3", 100ULL), "label:Charlie");
    EXPECT_FALSE(reader->Get("node:4", 100ULL).has_value());

    // Snapshot at t=200: node:1 updated, node:2 deleted.
    EXPECT_EQ(*reader->Get("node:1", 200ULL), "label:AliceV2");
    EXPECT_FALSE(reader->Get("node:2", 200ULL).has_value());   // tombstone
    EXPECT_EQ(*reader->Get("node:3", 200ULL), "label:Charlie");

    // Snapshot at t=300: node:2 back, node:4 added.
    EXPECT_EQ(*reader->Get("node:2", 300ULL), "label:BobV2");
    EXPECT_EQ(*reader->Get("node:4", 300ULL), "label:Dave");
}

void test_sstable_large_file_index_count_and_ordering()
{
    std::cout << "\n[18] SSTable -- large file: 500 keys x 2 versions = 1,000 records\n";
    TempSst t("large");

    constexpr int N = 500;

    Memtable m;
    for (int i = 0; i < N; ++i) {
        m.Put(PaddedKey(i), "v1:" + PaddedVal(i), 100ULL);
        m.Put(PaddedKey(i), "v2:" + PaddedVal(i), 200ULL);
    }
    EXPECT_EQ(m.NumEntries(), static_cast<size_t>(N * 2));

    const uint64_t file_sz = FlushMemtableToSSTable(
        m, t.path, /*bloom_bits_per_key=*/10, /*index_sparsity=*/16);

    EXPECT_TRUE(file_sz > 0u);
    EXPECT_EQ(fs::file_size(t.path), static_cast<std::uintmax_t>(file_sz));

    auto reader = SSTableReader::Open(t.path);

    // ── Index count ──────────────────────────────────────────────────────────
    // 1,000 records, sparsity=16.
    // Index entries created when records_added_ % 16 == 0:
    //   positions 0, 16, 32, ..., 992  ->  (992 - 0) / 16 + 1 = 63 entries.
    EXPECT_EQ(reader->NumIndexEntries(), 63u);

    // ── MVCC spot-checks at first, middle, and last keys ─────────────────────
    EXPECT_EQ(*reader->Get(PaddedKey(0),     100ULL), "v1:" + PaddedVal(0));
    EXPECT_EQ(*reader->Get(PaddedKey(0),     200ULL), "v2:" + PaddedVal(0));

    EXPECT_EQ(*reader->Get(PaddedKey(N / 2), 100ULL), "v1:" + PaddedVal(N / 2));
    EXPECT_EQ(*reader->Get(PaddedKey(N / 2), 200ULL), "v2:" + PaddedVal(N / 2));

    EXPECT_EQ(*reader->Get(PaddedKey(N - 1), 100ULL), "v1:" + PaddedVal(N - 1));
    EXPECT_EQ(*reader->Get(PaddedKey(N - 1), 200ULL), "v2:" + PaddedVal(N - 1));

    // Before the earliest timestamp -> nothing visible.
    EXPECT_FALSE(reader->Get(PaddedKey(0), 99ULL).has_value());

    // Key that was never written -> nullopt.
    EXPECT_FALSE(reader->Get("zzz_not_present", 999999ULL).has_value());

    // ── GetAllEntries: count and strict ordering ──────────────────────────────
    auto all = reader->GetAllEntries();
    EXPECT_EQ(all.size(), static_cast<size_t>(N * 2));

    // GetAllEntries() order for 2 versions per key looks like:
    //   (key:00000, 200), (key:00000, 100),   <- ts DESC within same user_key
    //   (key:00001, 200), (key:00001, 100),
    //   ...
    // Every adjacent pair must be strictly ordered (all (user_key, ts) are unique).
    int ordering_violations = 0;
    for (size_t i = 1; i < all.size(); ++i)
        if (!(all[i - 1].key < all[i].key))
            ++ordering_violations;

    EXPECT_EQ(ordering_violations, 0);
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main()
{
    std::cout << "===================================================\n";
    std::cout << "  GraphLSM -- Phase 1C: SSTable + BloomFilter Tests\n";
    std::cout << "===================================================\n";

    // Section 1: BloomFilter
    test_bloom_zero_false_negatives();
    test_bloom_fpr_sanity();
    test_bloom_serialise_roundtrip();
    test_bloom_empty_filter_all_false();
    test_bloom_varying_densities_no_false_negatives();

    // Section 2: SSTable core correctness
    test_sstable_empty_flush();
    test_sstable_single_entry_write_read();
    test_sstable_mvcc_snapshot_reads();
    test_sstable_tombstone_propagation();
    test_sstable_get_all_entries_sorted_order();
    test_sstable_bloom_blocks_absent_keys();

    // Section 3: Sparse index & binary search
    test_sstable_sparse_index_entry_count();
    test_sstable_binary_search_first_block_first_entry();
    test_sstable_binary_search_mid_block_entries();
    test_sstable_binary_search_last_entry_in_last_block();
    test_sstable_binary_search_exact_block_boundaries();

    // Section 4: End-to-end
    test_sstable_flush_pipeline_graph_workload();
    test_sstable_large_file_index_count_and_ordering();

    std::cout << "\n===================================================\n";
    std::cout << "  Results: " << g_pass << " passed, "
              << g_fail << " failed\n";
    std::cout << "===================================================\n";

    return (g_fail == 0) ? 0 : 1;
}