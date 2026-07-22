// ============================================================================
// Compaction.cpp — Phase 1d: Leveled Compaction Implementation
// GraphLSM Project
//
// All I/O uses standard C++17 <fstream>/<cstdint> — no POSIX, no OS-specific
// headers.  Safe to compile with MinGW on Windows.
// ============================================================================

#include "Compaction.h"

#include <fstream>
#include <stdexcept>
#include <cassert>
#include <cstring>      // std::memcpy
#include <algorithm>    // std::min

// ============================================================================
// Little-endian serialization helpers
// These avoid undefined behaviour from type-punning and work on all platforms.
// ============================================================================
namespace {

// Write a uint64_t in little-endian byte order.
void WriteU64LE(std::ofstream& out, uint64_t v) {
    uint8_t buf[8];
    buf[0] = static_cast<uint8_t>(v);
    buf[1] = static_cast<uint8_t>(v >>  8);
    buf[2] = static_cast<uint8_t>(v >> 16);
    buf[3] = static_cast<uint8_t>(v >> 24);
    buf[4] = static_cast<uint8_t>(v >> 32);
    buf[5] = static_cast<uint8_t>(v >> 40);
    buf[6] = static_cast<uint8_t>(v >> 48);
    buf[7] = static_cast<uint8_t>(v >> 56);
    out.write(reinterpret_cast<const char*>(buf), 8);
}

// Write a uint32_t in little-endian byte order.
void WriteU32LE(std::ofstream& out, uint32_t v) {
    uint8_t buf[4];
    buf[0] = static_cast<uint8_t>(v);
    buf[1] = static_cast<uint8_t>(v >>  8);
    buf[2] = static_cast<uint8_t>(v >> 16);
    buf[3] = static_cast<uint8_t>(v >> 24);
    out.write(reinterpret_cast<const char*>(buf), 4);
}

// Read a uint64_t in little-endian byte order.
uint64_t ReadU64LE(std::ifstream& in) {
    uint8_t buf[8];
    in.read(reinterpret_cast<char*>(buf), 8);
    if (in.gcount() != 8)
        throw std::runtime_error("ReadU64LE: unexpected end of file");
    return static_cast<uint64_t>(buf[0])
         | (static_cast<uint64_t>(buf[1]) <<  8)
         | (static_cast<uint64_t>(buf[2]) << 16)
         | (static_cast<uint64_t>(buf[3]) << 24)
         | (static_cast<uint64_t>(buf[4]) << 32)
         | (static_cast<uint64_t>(buf[5]) << 40)
         | (static_cast<uint64_t>(buf[6]) << 48)
         | (static_cast<uint64_t>(buf[7]) << 56);
}

// Read a uint32_t in little-endian byte order.
uint32_t ReadU32LE(std::ifstream& in) {
    uint8_t buf[4];
    in.read(reinterpret_cast<char*>(buf), 4);
    if (in.gcount() != 4)
        throw std::runtime_error("ReadU32LE: unexpected end of file");
    return static_cast<uint32_t>(buf[0])
         | (static_cast<uint32_t>(buf[1]) <<  8)
         | (static_cast<uint32_t>(buf[2]) << 16)
         | (static_cast<uint32_t>(buf[3]) << 24);
}

} // anonymous namespace

// ============================================================================
// sstable_io — SSTable serialization / deserialization
// ============================================================================

namespace sstable_io {

// ---------------------------------------------------------------------------
// File layout:
//
//   Offset 0   : magic     (uint64_t LE) = MAGIC
//   Offset 8   : version   (uint32_t LE) = VERSION
//   Offset 12  : reserved  (uint32_t LE) = 0          [padding to 16 B]
//   Offset 16  : entry_cnt (uint64_t LE)
//   Offset 24  : DATA SECTION — N × encoded entries
//
// Each entry:
//   [8]  timestamp  (uint64_t LE)
//   [4]  key_len    (uint32_t LE)
//   [key_len] key bytes
//   [4]  val_len    (uint32_t LE)
//   [val_len] value bytes
//
//   Footer (appended after data):
//   [8]  data_end_offset (uint64_t LE) — file position of first footer byte
//   [8]  magic           (uint64_t LE) = MAGIC   (sanity check on read)
// ---------------------------------------------------------------------------

uint64_t WriteSSTable(const std::string& path,
                      const std::vector<CompactedEntry>& entries)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("WriteSSTable: cannot open file for writing: " + path);
    }

    // --- Header ---
    WriteU64LE(out, MAGIC);
    WriteU32LE(out, VERSION);
    WriteU32LE(out, 0u);                                        // reserved
    WriteU64LE(out, static_cast<uint64_t>(entries.size()));

    uint64_t bytes_written = 24; // header size

    // --- Data section ---
    for (const auto& e : entries) {
        // timestamp
        WriteU64LE(out, e.key.timestamp);
        bytes_written += 8;

        // key
        const uint32_t key_len = static_cast<uint32_t>(e.key.user_key.size());
        WriteU32LE(out, key_len);
        out.write(e.key.user_key.data(), key_len);
        bytes_written += 4 + key_len;

        // value (may contain null bytes — treated as raw bytes)
        const uint32_t val_len = static_cast<uint32_t>(e.value.size());
        WriteU32LE(out, val_len);
        out.write(e.value.data(), val_len);
        bytes_written += 4 + val_len;
    }

    // --- Footer ---
    const uint64_t data_end = bytes_written; // position of footer start
    WriteU64LE(out, data_end);
    WriteU64LE(out, MAGIC);
    bytes_written += 16;

    out.flush();
    if (!out.good()) {
        throw std::runtime_error("WriteSSTable: I/O error writing: " + path);
    }

    return bytes_written;
}

std::vector<CompactedEntry> ReadSSTable(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("ReadSSTable: cannot open file for reading: " + path);
    }

    // --- Validate header ---
    const uint64_t magic = ReadU64LE(in);
    if (magic != MAGIC) {
        throw std::runtime_error("ReadSSTable: bad magic number in: " + path);
    }
    const uint32_t version = ReadU32LE(in);
    if (version != VERSION) {
        throw std::runtime_error("ReadSSTable: unsupported version " +
                                 std::to_string(version) + " in: " + path);
    }
    ReadU32LE(in);  // discard reserved field
    const uint64_t entry_cnt = ReadU64LE(in);

    // --- Read data ---
    std::vector<CompactedEntry> entries;
    entries.reserve(static_cast<size_t>(entry_cnt));

    for (uint64_t i = 0; i < entry_cnt; ++i) {
        CompactedEntry e;
        e.key.timestamp = ReadU64LE(in);

        const uint32_t key_len = ReadU32LE(in);
        e.key.user_key.resize(key_len);
        in.read(e.key.user_key.data(), key_len);
        if (static_cast<uint32_t>(in.gcount()) != key_len) {
            throw std::runtime_error("ReadSSTable: truncated key at entry " +
                                     std::to_string(i));
        }

        const uint32_t val_len = ReadU32LE(in);
        e.value.resize(val_len);
        in.read(e.value.data(), val_len);
        if (static_cast<uint32_t>(in.gcount()) != val_len) {
            throw std::runtime_error("ReadSSTable: truncated value at entry " +
                                     std::to_string(i));
        }

        entries.push_back(std::move(e));
    }

    // --- Validate footer ---
    const uint64_t footer_data_end = ReadU64LE(in);
    (void)footer_data_end; // used for future block-index integration
    const uint64_t footer_magic = ReadU64LE(in);
    if (footer_magic != MAGIC) {
        throw std::runtime_error("ReadSSTable: corrupt footer in: " + path);
    }

    return entries;
}

} // namespace sstable_io

// ============================================================================
// Compactor — constructor
// ============================================================================

Compactor::Compactor(std::vector<std::unique_ptr<SSTableReader>> readers,
                     std::string output_path,
                     bool purge_tombstones_at_bottom_level)
    : readers_(std::move(readers))
    , output_path_(std::move(output_path))
    , purge_tombstones_at_bottom_level_(purge_tombstones_at_bottom_level)
{}

// ============================================================================
// Compactor::PushReaderEntry
//
// If readers_[idx] is still valid, snapshot its current (key, value) and push
// a HeapEntry onto the min-heap.  Called during initialisation and after
// consuming an entry from a reader.
// ============================================================================

void Compactor::PushReaderEntry(MinHeap& heap, size_t idx) {
    SSTableReader* r = readers_[idx].get();
    if (r && r->Valid()) {
        heap.push(HeapEntry{
            r->CurrentKey(),
            r->CurrentValue(),
            idx
        });
    }
}

// ============================================================================
// Compactor::WriteEntry  (private helper, kept for potential future use)
//
// Writes a single entry to an already-open ofstream using the sstable_io
// entry encoding.  Currently the primary output path goes through
// sstable_io::WriteSSTable() which materialises the full vector first.
// This method is preserved here for streaming writes in a future phase.
// ============================================================================

void Compactor::WriteEntry(std::ofstream& out, const CompactedEntry& entry) {
    // timestamp
    uint8_t ts_buf[8];
    const uint64_t ts = entry.key.timestamp;
    ts_buf[0] = static_cast<uint8_t>(ts);
    ts_buf[1] = static_cast<uint8_t>(ts >>  8);
    ts_buf[2] = static_cast<uint8_t>(ts >> 16);
    ts_buf[3] = static_cast<uint8_t>(ts >> 24);
    ts_buf[4] = static_cast<uint8_t>(ts >> 32);
    ts_buf[5] = static_cast<uint8_t>(ts >> 40);
    ts_buf[6] = static_cast<uint8_t>(ts >> 48);
    ts_buf[7] = static_cast<uint8_t>(ts >> 56);
    out.write(reinterpret_cast<const char*>(ts_buf), 8);

    const uint32_t key_len = static_cast<uint32_t>(entry.key.user_key.size());
    uint8_t kl_buf[4];
    kl_buf[0] = static_cast<uint8_t>(key_len);
    kl_buf[1] = static_cast<uint8_t>(key_len >> 8);
    kl_buf[2] = static_cast<uint8_t>(key_len >> 16);
    kl_buf[3] = static_cast<uint8_t>(key_len >> 24);
    out.write(reinterpret_cast<const char*>(kl_buf), 4);
    out.write(entry.key.user_key.data(), key_len);

    const uint32_t val_len = static_cast<uint32_t>(entry.value.size());
    uint8_t vl_buf[4];
    vl_buf[0] = static_cast<uint8_t>(val_len);
    vl_buf[1] = static_cast<uint8_t>(val_len >> 8);
    vl_buf[2] = static_cast<uint8_t>(val_len >> 16);
    vl_buf[3] = static_cast<uint8_t>(val_len >> 24);
    out.write(reinterpret_cast<const char*>(vl_buf), 4);
    out.write(entry.value.data(), val_len);
}

// ============================================================================
// Compactor::MergeAndWrite  (private)
//
// Core algorithm — K-way merge with MVCC GC.
//
// Invariant exploited: InternalKey sorts by (user_key ASC, timestamp DESC).
// Therefore the min-heap always yields the lexicographically smallest user_key
// and, within the same user_key, the NEWEST (highest) timestamp first.
//
// MVCC GC rules applied here:
//   1. The first HeapEntry dequeued for any user_key has the highest timestamp.
//      It is always kept (as either a live record or a tombstone).
//   2. All subsequent HeapEntries for the same user_key are stale versions —
//      they are dropped regardless of whether the first entry is a tombstone.
//   3. Exception: if purge_tombstones_at_bottom_level_ == true AND the winner
//      is a tombstone, the tombstone itself is also dropped.
// ============================================================================

CompactionResult Compactor::MergeAndWrite() {
    CompactionResult result;
    result.output_file_path    = output_path_;
    result.entries_written     = 0;
    result.entries_dropped     = 0;
    result.tombstones_written  = 0;

    // -----------------------------------------------------------------------
    // Step 1: Position every reader at its first entry, then push into heap.
    // -----------------------------------------------------------------------
    MinHeap heap;
    for (size_t i = 0; i < readers_.size(); ++i) {
        if (readers_[i]) {
            readers_[i]->SeekToFirst();
            PushReaderEntry(heap, i);
        }
    }

    // -----------------------------------------------------------------------
    // Step 2: Drain the heap, applying MVCC GC.
    // -----------------------------------------------------------------------
    std::vector<CompactedEntry> output_entries;

    // Tracks the user_key of the last *emitted* record.
    // Used to skip older versions of a key already decided upon.
    std::string last_emitted_user_key;
    bool        first_entry = true;

    while (!heap.empty()) {
        // Pop the globally smallest (user_key, highest-timestamp) entry.
        HeapEntry current = heap.top();
        heap.pop();

        // Advance the source reader immediately so the heap stays balanced.
        readers_[current.reader_index]->Next();
        PushReaderEntry(heap, current.reader_index);

        const std::string& ukey = current.key.user_key;

        // -----------------------------------------------------------------------
        // MVCC GC decision:
        //
        // Is this user_key the same as the last one we emitted?
        //   YES → this is a stale older version — drop it.
        //   NO  → this is the newest version of a new key — evaluate and keep.
        // -----------------------------------------------------------------------
        if (!first_entry && ukey == last_emitted_user_key) {
            // Older version of a key we already emitted — discard.
            ++result.entries_dropped;
            continue;
        }

        // This is the first (= newest) version of this user_key.
        first_entry = false;
        last_emitted_user_key = ukey;

        const bool is_tombstone = (current.value == TOMBSTONE_SENTINEL);

        // Bottom-level optimisation: drop the tombstone itself — there are no
        // lower-level SSTables that could hold stale data for this key.
        if (is_tombstone && purge_tombstones_at_bottom_level_) {
            // The tombstone and all older data versions are suppressed.
            // We still need to skip any remaining older versions in the heap
            // for this same key; those will be caught by the check above
            // on subsequent iterations.
            ++result.entries_dropped;
            continue;
        }

        // Emit this entry to the output.
        CompactedEntry out_entry;
        out_entry.key   = current.key;
        out_entry.value = current.value;
        output_entries.push_back(std::move(out_entry));

        ++result.entries_written;
        if (is_tombstone) ++result.tombstones_written;
    }

    // -----------------------------------------------------------------------
    // Step 3: Write the merged, GC-filtered entries to the output SSTable.
    // -----------------------------------------------------------------------
    sstable_io::WriteSSTable(output_path_, output_entries);

    return result;
}

// ============================================================================
// Compactor::Run  (public)
// ============================================================================

CompactionResult Compactor::Run() {
    if (readers_.empty()) {
        throw std::runtime_error("Compactor::Run: no input readers provided");
    }
    if (output_path_.empty()) {
        throw std::runtime_error("Compactor::Run: output path is empty");
    }
    return MergeAndWrite();
}
