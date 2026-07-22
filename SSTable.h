#pragma once

/**
 * GraphLSM — SSTable.h
 * ─────────────────────────────────────────────────────────────────────────────
 * Sorted String Table: the immutable on-disk tier of the LSM storage engine.
 *
 * FILE LAYOUT  (four blocks, written sequentially)
 * ───────────────────────────────────────────────────────────────────────────
 *
 *  ┌─────────────────────────────────────────────────────────────────────┐
 *  │  DATA BLOCK                                                         │
 *  │  Records in InternalKey order: (user_key ASC, timestamp DESC)       │
 *  │  Each record:                                                       │
 *  │    [user_key_len : 8B BE] [value_len : 8B BE] [timestamp : 8B BE]  │
 *  │    [flags : 1B]  (bit 0 = is_tombstone)                             │
 *  │    [user_key bytes] [value bytes]                                   │
 *  │  Per-record overhead: 25 bytes.                                     │
 *  ├─────────────────────────────────────────────────────────────────────┤
 *  │  INDEX BLOCK                                                        │
 *  │    [num_entries : 8B BE]                                            │
 *  │    For each entry:                                                  │
 *  │      [key_len : 8B BE] [file_offset : 8B BE] [user_key bytes]      │
 *  │  One entry per kIndexSparsity data records (default 16).            │
 *  │  Stores the user_key of the FIRST record in each sparse block.      │
 *  ├─────────────────────────────────────────────────────────────────────┤
 *  │  FILTER BLOCK                                                       │
 *  │    Serialised BloomFilter (see BloomFilter.h format)                │
 *  │    Covers all unique user_keys in the SSTable.                      │
 *  ├─────────────────────────────────────────────────────────────────────┤
 *  │  FOOTER  (exactly 40 bytes, always at end of file)                  │
 *  │    [index_offset  : 8B BE]                                          │
 *  │    [index_size    : 8B BE]                                          │
 *  │    [filter_offset : 8B BE]                                          │
 *  │    [filter_size   : 8B BE]                                          │
 *  │    [magic         : 8B]  = "GRAPHLSM" (0x47 52 41 50 48 4C 53 4D)  │
 *  └─────────────────────────────────────────────────────────────────────┘
 *
 * READER ALGORITHM  (Get)
 * ──────────────────────
 *  1. BloomFilter probe (in-memory, no I/O):
 *       MayContain(user_key) == false  →  return nullopt immediately.
 *  2. Binary search in-memory index on user_key (ignoring timestamp):
 *       Find last entry where entry.user_key ≤ target user_key.
 *       If none, user_key is before all data  →  return nullopt.
 *  3. Seek to entry.file_offset, scan forward through data records:
 *       • record.user_key > target  →  not found, break.
 *       • record.user_key < target  →  skip (sparse overshoot).
 *       • record.user_key == target AND record.timestamp ≤ read_ts:
 *             first match is the correct MVCC version (timestamps DESC).
 *             tombstone  →  return nullopt.  live  →  return value.
 *       • record.user_key == target AND record.timestamp > read_ts:
 *             version too new  →  continue (next record is an older version).
 *
 * CROSS-PLATFORM
 * ──────────────
 * All file I/O uses std::fstream / std::ifstream / std::ofstream with
 * std::ios::binary.  Zero POSIX syscalls.  path.string() used everywhere
 * instead of path.c_str() (avoids wchar_t* on Windows/MinGW).
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "BloomFilter.h"
#include "Memtable.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace graphlsm {

// ─── Error types ─────────────────────────────────────────────────────────────

class SSTableIOError : public std::runtime_error {
public:
    explicit SSTableIOError(const std::string& msg)
        : std::runtime_error("SSTable I/O error: " + msg) {}
};

class SSTableFormatError : public std::runtime_error {
public:
    explicit SSTableFormatError(const std::string& msg)
        : std::runtime_error("SSTable format error: " + msg) {}
};

// ─── SSTableWriter ────────────────────────────────────────────────────────────

class SSTableWriter {
public:
    /**
     * @param path               Destination file. Created/truncated on open.
     * @param expected_entries   Used to pre-size the Bloom filter.
     *                           Pass memtable.NumEntries() for exact sizing.
     * @param bloom_bits_per_key Bloom filter density (default 10 → ~0.82% FPR).
     * @param index_sparsity     One index entry per N data records (default 16).
     * @throws SSTableIOError if the file cannot be created.
     */
    explicit SSTableWriter(const std::filesystem::path& path,
                            size_t expected_entries    = 1024,
                            int    bloom_bits_per_key  = 10,
                            size_t index_sparsity      = 16);

    ~SSTableWriter() = default;
    SSTableWriter(const SSTableWriter&)            = delete;
    SSTableWriter& operator=(const SSTableWriter&) = delete;

    /**
     * Add one versioned entry to the SSTable.
     *
     * PRECONDITION: entries must arrive in InternalKey order:
     *   (user_key ASC, timestamp DESC)
     * This invariant is guaranteed when the caller uses Memtable::GetAllEntries().
     *
     * @throws SSTableIOError on write failure.
     * @throws std::logic_error if called after Finish().
     */
    void Add(const Memtable::Entry& entry);

    /**
     * Finish — seal the SSTable.
     * Writes the index block, filter block, and footer; flushes and closes.
     * Must be called exactly once.
     *
     * @returns Total file size in bytes.
     * @throws SSTableIOError on write/flush failure.
     */
    [[nodiscard]] uint64_t Finish();

    [[nodiscard]] uint64_t NumRecords()  const noexcept { return records_added_; }
    [[nodiscard]] bool     IsFinished()  const noexcept { return finished_;       }

private:
    struct IndexEntry {
        std::string user_key;    // first user_key of this sparse block
        uint64_t    file_offset; // absolute byte offset of that record
    };

    std::filesystem::path    path_;
    std::ofstream            out_;
    BloomFilter              bloom_;
    size_t                   index_sparsity_;
    uint64_t                 records_added_;
    uint64_t                 current_offset_;
    std::vector<IndexEntry>  index_entries_;
    std::string              last_bloom_key_; // dedup: only Add new user_keys to filter
    bool                     finished_;
};

// ─── SSTableReader ────────────────────────────────────────────────────────────

class SSTableReader {
public:
    /**
     * Open an existing SSTable for reading.
     * Reads the footer, index block, and filter block into memory on Open().
     * Individual Get() calls open the file only when a bloom + index hit occurs.
     *
     * @throws SSTableIOError    on file open / read failure.
     * @throws SSTableFormatError on invalid magic or truncated blocks.
     */
    [[nodiscard]] static std::unique_ptr<SSTableReader>
    Open(const std::filesystem::path& path);

    ~SSTableReader() = default;
    SSTableReader(const SSTableReader&)            = delete;
    SSTableReader& operator=(const SSTableReader&) = delete;

    /**
     * MVCC point lookup.
     * Returns the value at the most recent version of user_key
     * whose timestamp ≤ read_timestamp.
     * Returns nullopt if absent or the visible version is a tombstone.
     *
     * Complexity: O(log I + B) where I = index entries, B = sparsity block size.
     */
    [[nodiscard]] std::optional<std::string>
    Get(const std::string& user_key, uint64_t read_timestamp) const;

    /**
     * In-memory Bloom probe — no file I/O.
     * Returns false iff user_key is DEFINITELY absent.
     */
    [[nodiscard]] bool MayContain(const std::string& user_key) const;

    /**
     * Return ALL data records in sorted order.
     * Used by the compaction merge pipeline (Phase 3).
     * Complexity: O(n).
     */
    [[nodiscard]] std::vector<Memtable::Entry> GetAllEntries() const;

    // Diagnostics
    [[nodiscard]] size_t   NumIndexEntries()    const noexcept { return index_.size(); }
    [[nodiscard]] uint64_t DataBlockSizeBytes() const noexcept { return index_block_offset_; }

private:
    // Only Open() constructs instances.
    SSTableReader() = default;

    struct IndexEntry {
        std::string user_key;
        uint64_t    file_offset;
    };

    std::filesystem::path        path_;
    std::unique_ptr<BloomFilter> bloom_;
    std::vector<IndexEntry>      index_;
    uint64_t                     index_block_offset_; // = byte where data block ends

    // Footer constants.
    static constexpr size_t   kFooterSize = 40u;
    static constexpr uint64_t kMagic      = 0x47524150484C534DULL; // "GRAPHLSM"
};

// ─── Flush pipeline ───────────────────────────────────────────────────────────

/**
 * FlushMemtableToSSTable
 * ──────────────────────
 * Atomically converts an in-memory Memtable into a new SSTable file.
 *
 * Procedure:
 *   1. memtable.GetAllEntries() → sorted entries (user_key ASC, ts DESC).
 *   2. SSTableWriter::Add() for each entry.
 *   3. SSTableWriter::Finish() → seals the file.
 *
 * The Memtable is NOT modified. The caller is responsible for subsequently
 * calling WAL::Reset() to recycle the write-ahead log.
 *
 * @param memtable           Source (read-only via GetAllEntries).
 * @param path               Destination SSTable file (created or overwritten).
 * @param bloom_bits_per_key Bloom filter density (default 10).
 * @param index_sparsity     Index granularity: 1 entry per N records (default 16).
 * @returns Total SSTable file size in bytes.
 * @throws SSTableIOError on I/O failure.
 */
[[nodiscard]] uint64_t FlushMemtableToSSTable(
    const Memtable&              memtable,
    const std::filesystem::path& path,
    int                          bloom_bits_per_key = 10,
    size_t                       index_sparsity     = 16);

} // namespace graphlsm