// ============================================================================
// Compaction.h — Phase 1d: Leveled Compaction with MVCC Garbage Collection
// GraphLSM Project
//
// Design:
//   The Compactor performs a K-way merge across N sorted SSTableReaders using a
//   std::priority_queue (min-heap). It enforces MVCC semantics: for each unique
//   user_key, only the version with the highest timestamp is retained. Tombstones
//   suppress all older versions of a key but are themselves written to the output
//   SSTable so that readers in lower levels know the key has been deleted.
//
// Tombstone sentinel: a record whose value equals TOMBSTONE_SENTINEL ("\x00DEL")
//   indicates that the key was deleted at that timestamp.
//
// Platform: Windows/MinGW — uses only standard C++17 <fstream> I/O.
// ============================================================================

#pragma once

#include <string>
#include <vector>
#include <queue>
#include <memory>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Forward declarations for types defined in prior phases.
// These structs must match the implementations from Phase 1a/1b/1c exactly.
// ---------------------------------------------------------------------------

// InternalKey: composite key used inside the storage engine.
//   Comparison order: user_key ASC, then timestamp DESC (newest first).
struct InternalKey {
    std::string user_key;
    uint64_t    timestamp;  // epoch nanoseconds or monotonic sequence number

    // Strict weak ordering used by the skip-list and SSTable block format.
    bool operator<(const InternalKey& other) const noexcept {
        if (user_key != other.user_key)
            return user_key < other.user_key;
        // Higher timestamp == newer; within same user_key newer comes first.
        return timestamp > other.timestamp;   // DESC on timestamp
    }

    bool operator==(const InternalKey& other) const noexcept {
        return user_key == other.user_key && timestamp == other.timestamp;
    }
};

// ---------------------------------------------------------------------------
// Tombstone sentinel value.
// A record is a deletion marker iff its value equals this string.
// ---------------------------------------------------------------------------
inline constexpr const char* TOMBSTONE_SENTINEL = "\x00DEL";

// ---------------------------------------------------------------------------
// SSTableReader — minimal interface assumed from Phase 1c.
// The compactor iterates through the reader using this cursor API.
// ---------------------------------------------------------------------------
class SSTableReader {
public:
    virtual ~SSTableReader() = default;

    // Returns true if there is at least one more entry to read.
    virtual bool Valid() const = 0;

    // Advance to the next entry.  Must only be called when Valid() == true.
    virtual void Next() = 0;

    // Return the InternalKey of the current entry.
    virtual InternalKey CurrentKey() const = 0;

    // Return the value of the current entry.
    virtual std::string CurrentValue() const = 0;

    // Seek to the first entry >= target.  Used during compaction warm-up.
    virtual void SeekToFirst() = 0;
};

// ---------------------------------------------------------------------------
// CompactedEntry — one record emitted by the Compactor after GC.
// ---------------------------------------------------------------------------
struct CompactedEntry {
    InternalKey key;
    std::string value;

    // Convenience: is this entry a tombstone?
    bool IsTombstone() const noexcept {
        return value == TOMBSTONE_SENTINEL;
    }
};

// ---------------------------------------------------------------------------
// CompactionResult — summary returned after a successful compaction run.
// ---------------------------------------------------------------------------
struct CompactionResult {
    std::string output_file_path;   // Absolute or relative path to the new SSTable
    uint64_t    entries_written;    // Number of live + tombstone records written
    uint64_t    entries_dropped;    // Number of stale MVCC versions GC'd away
    uint64_t    tombstones_written; // Subset of entries_written that are tombstones
};

// ---------------------------------------------------------------------------
// Compactor — main Phase 1d class.
//
// Usage:
//   std::vector<std::unique_ptr<SSTableReader>> readers = ...;
//   Compactor c(std::move(readers), "output/level1_compacted.sst");
//   CompactionResult result = c.Run();
// ---------------------------------------------------------------------------
class Compactor {
public:
    // Construct a Compactor.
    //
    // @param readers        Owning vector of SSTableReader instances.  Each reader
    //                       must be positioned at its first entry (SeekToFirst()
    //                       is called internally during Run()).
    // @param output_path    File system path for the output SSTable.  The parent
    //                       directory must already exist.
    // @param purge_tombstones_at_bottom_level
    //                       When true (bottom level of the LSM tree), tombstones
    //                       themselves are also dropped after GC — there are no
    //                       lower levels that could still hold stale data.
    //                       Defaults to false (safe for all intermediate levels).
    explicit Compactor(std::vector<std::unique_ptr<SSTableReader>> readers,
                       std::string output_path,
                       bool purge_tombstones_at_bottom_level = false);

    ~Compactor() = default;

    // Non-copyable; movable.
    Compactor(const Compactor&)            = delete;
    Compactor& operator=(const Compactor&) = delete;
    Compactor(Compactor&&)                 = default;
    Compactor& operator=(Compactor&&)      = default;

    // Execute the compaction and write the result to disk.
    // Throws std::runtime_error on I/O failure.
    CompactionResult Run();

private:
    // -----------------------------------------------------------------------
    // HeapEntry: one slot in the K-way merge priority queue.
    // Holds a snapshot of the current (key, value) from one SSTableReader,
    // plus the index of that reader so we can call Next() on it.
    // -----------------------------------------------------------------------
    struct HeapEntry {
        InternalKey key;
        std::string value;
        size_t      reader_index;  // index into readers_

        // Min-heap ordering: smallest InternalKey surfaces first.
        // Since InternalKey::operator< sorts user_key ASC / timestamp DESC,
        // the heap will yield the newest version of each user_key first.
        bool operator>(const HeapEntry& other) const noexcept {
            return other.key < key;  // invert for min-heap via std::greater
        }
    };

    using MinHeap = std::priority_queue<HeapEntry,
                                        std::vector<HeapEntry>,
                                        std::greater<HeapEntry>>;

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    // Push the current entry of readers_[idx] onto the heap (if valid).
    void PushReaderEntry(MinHeap& heap, size_t idx);

    // Merge all reader streams into a GC-filtered sequence and write to disk.
    CompactionResult MergeAndWrite();

    // Write a single CompactedEntry into the open output file stream.
    // Format (binary, little-endian):
    //   [8 bytes]  timestamp (uint64_t)
    //   [4 bytes]  key length (uint32_t)
    //   [N bytes]  key data
    //   [4 bytes]  value length (uint32_t)
    //   [M bytes]  value data
    void WriteEntry(std::ofstream& out, const CompactedEntry& entry);

    // -----------------------------------------------------------------------
    // Data members
    // -----------------------------------------------------------------------
    std::vector<std::unique_ptr<SSTableReader>> readers_;
    std::string                                 output_path_;
    bool                                        purge_tombstones_at_bottom_level_;
};

// ---------------------------------------------------------------------------
// SimpleSSTableWriter — standalone utility used by tests and Compactor::Run().
//
// Writes a sequence of CompactedEntry records to an SSTable file using the
// same binary format as WriteEntry() above.  Designed to be drop-in
// replaceable with the production SSTableWriter from Phase 1b once integrated.
//
// File layout:
//   [Header] magic (8 bytes) + version (4 bytes) + entry_count (8 bytes)
//   [Data  ] N × encoded entries (variable length)
//   [Footer] data_end_offset (8 bytes) + magic (8 bytes)
// ---------------------------------------------------------------------------
namespace sstable_io {

    constexpr uint64_t MAGIC   = 0x4C534D4752415048ULL;  // "LSMGRAPH" LE
    constexpr uint32_t VERSION = 1;

    // Write entries to path.  Returns number of bytes written.
    // Throws std::runtime_error on failure.
    uint64_t WriteSSTable(const std::string& path,
                          const std::vector<CompactedEntry>& entries);

    // Read all entries back from path.
    // Throws std::runtime_error on failure or corruption.
    std::vector<CompactedEntry> ReadSSTable(const std::string& path);

} // namespace sstable_io
