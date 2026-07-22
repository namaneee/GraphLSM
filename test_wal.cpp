/**
 * GraphLSM — test_wal.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * Tests for WAL and CRC32.
 * Covers: write/read round-trip, crash recovery, torn-write tolerance,
 *         mid-file corruption detection, Reset(), empty-file recovery,
 *         CRC32 correctness, and MVCC timestamp preservation.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "WAL.h"
#include "CRC32.h"
#include "Memtable.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace graphlsm;
namespace fs = std::filesystem;

// ─── Test harness ────────────────────────────────────────────────────────────

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_TRUE(expr)                                                   \
    do {                                                                    \
        if (!(expr)) {                                                      \
            std::cerr << "  FAIL  " << __FILE__ << ":" << __LINE__         \
                      << "  →  " << #expr << "\n";                         \
            ++g_fail;                                                       \
        } else { ++g_pass; }                                               \
    } while (false)

#define EXPECT_EQ(a,b)    EXPECT_TRUE((a)==(b))
#define EXPECT_FALSE(e)   EXPECT_TRUE(!(e))

// ─── Temp file helper ─────────────────────────────────────────────────────────

struct TempFile {
    fs::path path;
    explicit TempFile(const std::string& name)
        : path(fs::temp_directory_path() / ("graphlsm_test_" + name + ".wal"))
    {
        fs::remove(path); // start clean
    }
    ~TempFile() { fs::remove(path); }
};

// ─── CRC32 tests ─────────────────────────────────────────────────────────────

void test_crc32_known_values() {
    std::cout << "\n[1] CRC32 — known vectors\n";

    // CRC32 of empty string is 0x00000000.
    EXPECT_EQ(CRC32("", 0), 0x00000000U);

    // CRC32("123456789") = 0xCBF43926 (standard test vector).
    const char* v = "123456789";
    EXPECT_EQ(CRC32(v, 9), 0xCBF43926U);

    // Same via std::string overload.
    EXPECT_EQ(CRC32(std::string("123456789")), 0xCBF43926U);

    // Two different strings must differ.
    EXPECT_TRUE(CRC32("hello", 5) != CRC32("world", 5));

    // Single-byte change must flip the CRC.
    std::string s1 = "GraphLSM";
    std::string s2 = "GraphLSN"; // last char differs
    EXPECT_TRUE(CRC32(s1) != CRC32(s2));
}

// ─── WAL write / recover round-trip ──────────────────────────────────────────

void test_wal_basic_roundtrip() {
    std::cout << "\n[2] WAL — basic write + recover round-trip\n";
    TempFile tf("roundtrip");

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("node:1", "Alice",   100ULL);
        wal->LogPut("node:2", "Bob",     200ULL);
        wal->LogDelete("node:1",         300ULL);
        wal->LogPut("node:1", "AliceV2", 400ULL);

        EXPECT_EQ(wal->RecordsWritten(), 4ULL);
        EXPECT_TRUE(wal->BytesWritten()  > 0ULL);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 4u);

    // node:1 at ts=100: v1 visible
    EXPECT_EQ(*m.Get("node:1", 100ULL), "Alice");
    // node:1 at ts=300: tombstone
    EXPECT_FALSE(m.Get("node:1", 300ULL).has_value());
    // node:1 at ts=400: resurrected
    EXPECT_EQ(*m.Get("node:1", 400ULL), "AliceV2");
    // node:2 present
    EXPECT_EQ(*m.Get("node:2", 200ULL), "Bob");
}

void test_wal_empty_file_recovery() {
    std::cout << "\n[3] WAL — recover from non-existent file\n";
    fs::path missing = fs::temp_directory_path() / "graphlsm_test_missing.wal";
    fs::remove(missing);

    Memtable m;
    // Must return 0 (not throw).
    size_t replayed = WAL::Recover(missing, m);
    EXPECT_EQ(replayed, 0u);
    EXPECT_TRUE(m.Empty());
}

void test_wal_torn_write_tolerance() {
    std::cout << "\n[4] WAL — torn write at tail is tolerated\n";
    TempFile tf("torn");

    // Write two good records.
    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("A", "alpha", 10ULL);
        wal->LogPut("B", "beta",  20ULL);
    }

    // Corrupt the last few bytes to simulate a torn write.
    {
        std::fstream f(tf.path, std::ios::in | std::ios::out | std::ios::binary);
        EXPECT_TRUE(f.is_open());
        // Seek to near end and overwrite with junk.
        f.seekp(-4, std::ios::end);
        uint8_t junk[4] = {0xFF, 0xFF, 0xFF, 0xFF};
        f.write(reinterpret_cast<char*>(junk), 4);
    }

    // Append 5 bytes of garbage (partial torn record).
    {
        std::ofstream f(tf.path, std::ios::app | std::ios::binary);
        f.write("\xDE\xAD\xBE", 3); // partial magic, no complete header
    }

    // Recovery must tolerate this: replay only the first good record
    // (second is corrupt), stop at torn tail.
    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 1u); // only "A" survives; "B" has CRC corruption
    EXPECT_EQ(*m.Get("A", 10ULL), "alpha");
    EXPECT_FALSE(m.Get("B", 20ULL).has_value());
}

void test_wal_reset() {
    std::cout << "\n[5] WAL — Reset() truncates and new records are replayed\n";
    TempFile tf("reset");

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("old_key", "old_val", 1ULL);
        wal->Reset();
        // After reset, write new records.
        wal->LogPut("new_key", "new_val", 2ULL);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 1u);
    EXPECT_FALSE(m.Get("old_key", 100ULL).has_value()); // flushed away
    EXPECT_EQ(*m.Get("new_key", 2ULL), "new_val");
}

void test_wal_mvcc_timestamps_preserved() {
    std::cout << "\n[6] WAL — uint64_t timestamps survive round-trip\n";
    TempFile tf("timestamps");

    const uint64_t ts_min  = 1ULL;
    const uint64_t ts_mid  = 1'000'000'000'000ULL;   // ~year 2001 in ms
    const uint64_t ts_large = UINT64_MAX - 1;          // near-max, legal value

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("k", "v1", ts_min);
        wal->LogPut("k", "v2", ts_mid);
        wal->LogPut("k", "v3", ts_large);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 3u);

    EXPECT_EQ(*m.Get("k", ts_min),   "v1");
    EXPECT_EQ(*m.Get("k", ts_mid),   "v2");
    EXPECT_EQ(*m.Get("k", ts_large), "v3");
}

void test_wal_empty_value() {
    std::cout << "\n[7] WAL — empty value string is legal (not a tombstone)\n";
    TempFile tf("emptyval");

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("k", "", 50ULL); // explicit empty value — valid PUT
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 1u);
    // GET should return an empty string (present, not nullopt).
    auto v = m.Get("k", 50ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(*v, "");
}

void test_wal_large_payload() {
    std::cout << "\n[8] WAL — large key and value (64 KB each)\n";
    TempFile tf("large");

    const std::string big_key(1024,        'K');
    const std::string big_val(64 * 1024,   'V');

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut(big_key, big_val, 999ULL);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 1u);

    auto v = m.Get(big_key, 999ULL);
    EXPECT_TRUE(v.has_value());
    EXPECT_EQ(v->size(), big_val.size());
    EXPECT_EQ(*v, big_val);
}

void test_wal_many_records() {
    std::cout << "\n[9] WAL — 1,000 records write + recover\n";
    TempFile tf("many");

    constexpr int N = 1000;
    {
        auto wal = WAL::Open(tf.path);
        for (int i = 0; i < N; ++i) {
            wal->LogPut("key:" + std::to_string(i),
                        "val:" + std::to_string(i),
                        static_cast<uint64_t>(i + 1));
        }
        EXPECT_EQ(static_cast<int>(wal->RecordsWritten()), N);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, static_cast<size_t>(N));
    EXPECT_EQ(m.NumEntries(), static_cast<size_t>(N));

    // Spot-check boundaries.
    EXPECT_EQ(*m.Get("key:0",         1ULL),                      "val:0");
    EXPECT_EQ(*m.Get("key:999", static_cast<uint64_t>(N)), "val:999");
}

void test_wal_reopen_append() {
    std::cout << "\n[10] WAL — close, reopen, append — both batches recovered\n";
    TempFile tf("reopen");

    {
        auto wal = WAL::Open(tf.path);
        wal->LogPut("first", "batch1", 10ULL);
    }
    {
        // Simulates crash recovery: reopen without Reset().
        auto wal = WAL::Open(tf.path);
        wal->LogPut("second", "batch2", 20ULL);
    }

    Memtable m;
    size_t replayed = WAL::Recover(tf.path, m);
    EXPECT_EQ(replayed, 2u);
    EXPECT_EQ(*m.Get("first",  10ULL), "batch1");
    EXPECT_EQ(*m.Get("second", 20ULL), "batch2");
}

void test_wal_empty_key_rejected() {
    std::cout << "\n[11] WAL — empty key is rejected\n";
    TempFile tf("emptykey");

    auto wal = WAL::Open(tf.path);
    bool threw = false;
    try {
        wal->LogPut("", "val", 1ULL);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    threw = false;
    try {
        wal->LogDelete("", 1ULL);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

// ─── Main ────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "═══════════════════════════════════════════════════\n";
    std::cout << "  GraphLSM — WAL + CRC32 Test Suite\n";
    std::cout << "═══════════════════════════════════════════════════\n";

    test_crc32_known_values();
    test_wal_basic_roundtrip();
    test_wal_empty_file_recovery();
    test_wal_torn_write_tolerance();
    test_wal_reset();
    test_wal_mvcc_timestamps_preserved();
    test_wal_empty_value();
    test_wal_large_payload();
    test_wal_many_records();
    test_wal_reopen_append();
    test_wal_empty_key_rejected();

    std::cout << "\n═══════════════════════════════════════════════════\n";
    std::cout << "  Results: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "═══════════════════════════════════════════════════\n";

    return (g_fail == 0) ? 0 : 1;
}