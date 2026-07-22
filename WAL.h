#pragma once

/**
 * GraphLSM — WAL.h
 * ─────────────────────────────────────────────────────────────────────────────
 * Write-Ahead Log: append-only durability layer sitting in front of Memtable.
 *
 * CROSS-PLATFORM DESIGN
 * ─────────────────────
 * This implementation uses only standard C++ <fstream> with std::ios::binary
 * on every file open. This is mandatory: without std::ios::binary, Windows
 * (MinGW / MSVC) silently translates '\n' → "\r\n" on write and "\r\n" → '\n'
 * on read, corrupting every binary record in the WAL.
 *
 * No POSIX syscalls (open, write, read, close, fdatasync, fsync) are used.
 * Durability is achieved via std::ostream::flush(), which maps to fflush(3)
 * and the underlying OS write-through as far as the C++ runtime allows.
 *
 * Note on OS-level durability:
 *   std::flush() does NOT guarantee that data reaches magnetic/flash storage
 *   on a kernel crash — it flushes the C++ runtime buffer to the OS page
 *   cache. Full fsync/fdatasync durability requires platform-specific calls
 *   and is intentionally out of scope for the cross-platform build. The WAL
 *   still protects against process crashes and graceful OS shutdowns.
 *
 * GUARANTEES
 * ──────────
 *  1. Integrity    — each record carries a CRC32 checksum over its entire
 *                    contents. Bit-flip or silent corruption is detected at
 *                    recovery time.
 *  2. Atomicity    — a record is either fully present and CRC-valid, or
 *                    detected as a corrupt tail and silently discarded.
 *  3. Idempotency  — WAL::Recover() replays into Memtable::Put/Delete, which
 *                    are idempotent for identical (key, timestamp) pairs.
 *  4. Binary-safe  — std::ios::binary prevents all newline translation.
 *
 * RECORD WIRE FORMAT  (all integers big-endian)
 * ──────────────────
 *  Offset  Size  Field
 *  ──────  ────  ──────────────────────────────────────────────────────────
 *   0       4    Magic bytes: 0xDE 0xAD 0xBE 0xEF
 *   4       1    RecordType: kPut=0x01, kDelete=0x02
 *   5       8    key_length   (uint64_t BE)
 *  13       8    value_length (uint64_t BE, always 0 for kDelete)
 *  21       8    timestamp    (uint64_t BE)
 *  29       4    CRC32 of bytes [0..28] + key_bytes + value_bytes
 *  33      [key_length]    key bytes
 *  33+K    [value_length]  value bytes
 *
 *  Total fixed header: 33 bytes.
 *  Total record size : 33 + key_length + value_length bytes.
 *
 * RECOVERY ALGORITHM
 * ──────────────────
 *  Read records sequentially from offset 0.
 *  For each record:
 *    • Read 33-byte header. EOF at record boundary → clean stop.
 *    • Verify magic — mismatch → stop (truncated tail or blank file).
 *    • Read key + value payloads. Short read → torn tail, stop.
 *    • Recompute CRC32 — mismatch → torn tail, stop.
 *    • Replay into Memtable via Put or Delete.
 *  Partial records at the tail are always tolerated (crash during write).
 *  Unknown record type in the middle → WALCorruptionError (not torn tail).
 *
 * LIFECYCLE
 * ─────────
 *  WAL::Open(path)   — opens or creates the log file for appending.
 *  WAL::LogPut()     — appends a PUT record and flushes.
 *  WAL::LogDelete()  — appends a DELETE record and flushes.
 *  WAL::Recover()    — replays all valid records into a Memtable.
 *  WAL::Reset()      — truncates the file to zero (post-flush log recycling).
 *  WAL::SyncDir()    — no-op on this build; retained for API compatibility.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "Memtable.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace graphlsm {

// ─── RecordType ──────────────────────────────────────────────────────────────

enum class RecordType : uint8_t {
    kPut    = 0x01,
    kDelete = 0x02,
};

// ─── WAL Error Types ─────────────────────────────────────────────────────────

/**
 * Thrown when a corrupt (non-tail) record is detected during recovery.
 * Tail corruption (torn write) is silently stopped, not thrown.
 */
class WALCorruptionError : public std::runtime_error {
public:
    explicit WALCorruptionError(const std::string& msg)
        : std::runtime_error("WAL corruption: " + msg) {}
};

/**
 * Thrown on unrecoverable file I/O failures (open, write, flush, seek).
 */
class WALIOError : public std::runtime_error {
public:
    explicit WALIOError(const std::string& msg)
        : std::runtime_error("WAL I/O error: " + msg) {}
};

// ─── WAL ─────────────────────────────────────────────────────────────────────

class WAL {
public:
    // ── Constants ──────────────────────────────────────────────────────────

    static constexpr uint32_t kMagic      = 0xDEADBEEFU;
    static constexpr size_t   kHeaderSize = 33; // bytes (see wire format above)

    // ── Factory ────────────────────────────────────────────────────────────

    /**
     * Open — opens or creates a WAL file at `path` in binary-append mode.
     *
     * If the file already exists (crash-recovery scenario), existing records
     * are preserved and new records are appended after them.
     *
     * @throws WALIOError if the file cannot be opened.
     */
    [[nodiscard]] static std::unique_ptr<WAL>
    Open(const std::filesystem::path& path);

    // Non-copyable, non-movable (owns stream state).
    WAL(const WAL&)            = delete;
    WAL& operator=(const WAL&) = delete;
    WAL(WAL&&)                 = delete;
    WAL& operator=(WAL&&)      = delete;

    ~WAL() = default; // std::ofstream closes itself in its destructor.

    // ── Write path ─────────────────────────────────────────────────────────

    /**
     * LogPut — serialises and appends a PUT record, then flushes.
     * @throws WALIOError on write or flush failure.
     * Time: O(|key| + |value|)
     */
    void LogPut(const std::string& key,
                const std::string& value,
                uint64_t           timestamp);

    /**
     * LogDelete — serialises and appends a DELETE (tombstone) record, then flushes.
     * @throws WALIOError on write or flush failure.
     * Time: O(|key|)
     */
    void LogDelete(const std::string& key, uint64_t timestamp);

    // ── Recovery ───────────────────────────────────────────────────────────

    /**
     * Recover — replays all valid records in the WAL file into `memtable`.
     *
     * Opens an independent std::ifstream (binary, read-only). Stops replay
     * at the first magic mismatch, short read, or CRC failure — all treated
     * as a torn tail and silently discarded. Only an unknown record type
     * mid-file raises WALCorruptionError.
     *
     * @param path      Path to the WAL file to replay.
     * @param memtable  Target Memtable to receive replayed records.
     * @returns         Number of records successfully replayed.
     *
     * @throws WALIOError         on file open/read failure (not ENOENT).
     * @throws WALCorruptionError on unknown record type in a valid record.
     *
     * Static — does not require a live WAL write handle.
     * Time: O(n) where n = total bytes in the file.
     */
    static size_t Recover(const std::filesystem::path& path,
                          Memtable&                    memtable);

    // ── Maintenance ────────────────────────────────────────────────────────

    /**
     * Reset — truncates the WAL to zero length by closing and re-opening
     * with std::ios::trunc, then re-opening in append mode.
     * Called after a successful Memtable → SSTable flush.
     *
     * @throws WALIOError on failure.
     */
    void Reset();

    /**
     * SyncDir — no-op on this cross-platform build.
     * On Linux a caller would fsync(dirfd) here; on Windows directory
     * fsyncing is not exposed via a portable API. Retained so the call
     * site compiles unchanged on all platforms.
     */
    void SyncDir() noexcept { /* intentional no-op */ }

    // ── Metrics ────────────────────────────────────────────────────────────

    [[nodiscard]] uint64_t RecordsWritten() const noexcept { return records_written_; }
    [[nodiscard]] uint64_t BytesWritten()   const noexcept { return bytes_written_;   }

private:
    explicit WAL(std::filesystem::path path, std::ofstream stream);

    /**
     * WriteRecord — assembles the full binary record into a single
     * std::string buffer, writes it in one .write() call, then .flush()es.
     *
     * Single-buffer write keeps the record contiguous; flush() pushes it
     * from the C++ runtime buffer to the OS page cache.
     */
    void WriteRecord(RecordType         type,
                     const std::string& key,
                     const std::string& value,
                     uint64_t           timestamp);

    std::filesystem::path path_;
    std::ofstream         stream_;   // binary, append — replaces raw POSIX fd
    uint64_t              records_written_;
    uint64_t              bytes_written_;
};

} // namespace graphlsm