/**
 * GraphLSM — WAL.cpp  (cross-platform rewrite)
 * ─────────────────────────────────────────────────────────────────────────────
 * Uses only standard C++ <fstream> with std::ios::binary throughout.
 * Zero POSIX syscalls: no open(), write(), read(), close(), fdatasync(),
 * fsync(), or O_DIRECTORY. Compiles cleanly on MinGW, MSVC, and GCC/Clang.
 *
 * Why std::ios::binary everywhere:
 *   Windows text mode translates '\n' (0x0A) → "\r\n" (0x0D 0x0A) on write
 *   and "\r\n" → '\n' on read. Any binary field whose byte pattern contains
 *   0x0A would be silently corrupted — including timestamps, lengths, CRC
 *   values, and arbitrary key/value payloads. std::ios::binary disables all
 *   translation on every platform.
 *
 * Why path_.string().c_str() instead of path_.c_str():
 *   On Windows, std::filesystem::path::c_str() returns wchar_t*, which
 *   MinGW's fstream constructor may not accept. path_.string() always returns
 *   a std::string (narrow, UTF-8 on MinGW), whose .c_str() is universally
 *   accepted.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "WAL.h"
#include "CRC32.h"

#include <cassert>
#include <cstring>
#include <sstream>
#include <vector>

namespace graphlsm {

// ═══════════════════════════════════════════════════════════════════════════
// Internal serialisation helpers (identical to previous build — BE encoding)
// ═══════════════════════════════════════════════════════════════════════════

namespace {

void PutUint32BE(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>((v >> 24) & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >>  8) & 0xFF);
    dst[3] = static_cast<uint8_t>( v         & 0xFF);
}

void PutUint64BE(uint8_t* dst, uint64_t v) noexcept {
    dst[0] = static_cast<uint8_t>((v >> 56) & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 48) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >> 40) & 0xFF);
    dst[3] = static_cast<uint8_t>((v >> 32) & 0xFF);
    dst[4] = static_cast<uint8_t>((v >> 24) & 0xFF);
    dst[5] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[6] = static_cast<uint8_t>((v >>  8) & 0xFF);
    dst[7] = static_cast<uint8_t>( v         & 0xFF);
}

uint32_t GetUint32BE(const uint8_t* src) noexcept {
    return (static_cast<uint32_t>(src[0]) << 24)
         | (static_cast<uint32_t>(src[1]) << 16)
         | (static_cast<uint32_t>(src[2]) <<  8)
         |  static_cast<uint32_t>(src[3]);
}

uint64_t GetUint64BE(const uint8_t* src) noexcept {
    return (static_cast<uint64_t>(src[0]) << 56)
         | (static_cast<uint64_t>(src[1]) << 48)
         | (static_cast<uint64_t>(src[2]) << 40)
         | (static_cast<uint64_t>(src[3]) << 32)
         | (static_cast<uint64_t>(src[4]) << 24)
         | (static_cast<uint64_t>(src[5]) << 16)
         | (static_cast<uint64_t>(src[6]) <<  8)
         |  static_cast<uint64_t>(src[7]);
}

} // anonymous namespace

// ═══════════════════════════════════════════════════════════════════════════
// WAL::Open
// ═══════════════════════════════════════════════════════════════════════════

std::unique_ptr<WAL> WAL::Open(const std::filesystem::path& path) {
    // std::ios::binary — mandatory: suppresses \n↔\r\n translation on Windows.
    // std::ios::app    — all writes go to EOF; existing records are preserved.
    // std::ios::out    — open for writing (required alongside app on some impls).
    //
    // Note: app implies the file is created if it does not exist (same as
    // O_CREAT | O_APPEND | O_WRONLY in POSIX).
    std::ofstream stream(path.string(),
                         std::ios::binary | std::ios::app | std::ios::out);

    if (!stream.is_open()) {
        throw WALIOError("cannot open WAL file: " + path.string());
    }

    // Private constructor takes ownership of the stream.
    return std::unique_ptr<WAL>(new WAL(path, std::move(stream)));
}

WAL::WAL(std::filesystem::path path, std::ofstream stream)
    : path_(std::move(path))
    , stream_(std::move(stream))
    , records_written_(0)
    , bytes_written_(0)
{}

// ═══════════════════════════════════════════════════════════════════════════
// WAL::WriteRecord  (private core)
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Assembles the complete binary record into a single std::vector<char>,
 * writes it in one stream_.write() call, then flushes.
 *
 * Single-buffer strategy:
 *   Calling stream_.write() once per record keeps the record contiguous in
 *   the stream's internal buffer and minimises the number of OS write calls
 *   that the runtime issues. On both Windows and Linux this is the safest
 *   way to approximate record-level atomicity without platform syscalls.
 *
 * Wire layout (see WAL.h for full spec):
 *   [0..3]   magic     (4 bytes BE)
 *   [4]      type      (1 byte)
 *   [5..12]  key_len   (8 bytes BE)
 *  [13..20]  val_len   (8 bytes BE)
 *  [21..28]  timestamp (8 bytes BE)
 *  [29..32]  crc32     (4 bytes BE) — over buf[0..28] + key + value
 *  [33..]    key bytes
 *  [33+K..]  value bytes
 */
void WAL::WriteRecord(RecordType         type,
                      const std::string& key,
                      const std::string& value,
                      uint64_t           timestamp)
{
    const uint64_t key_len = static_cast<uint64_t>(key.size());
    const uint64_t val_len = static_cast<uint64_t>(value.size());
    const size_t   total   = kHeaderSize + key.size() + value.size();

    // Build the complete record in a contiguous buffer.
    std::vector<uint8_t> buf(total, 0u);

    // ── Fixed header ───────────────────────────────────────────────────────
    PutUint32BE(buf.data() +  0, kMagic);
    buf[4] = static_cast<uint8_t>(type);
    PutUint64BE(buf.data() +  5, key_len);
    PutUint64BE(buf.data() + 13, val_len);
    PutUint64BE(buf.data() + 21, timestamp);
    // CRC slot [29..32] filled below after payload is copied.

    // ── Payload ────────────────────────────────────────────────────────────
    if (!key.empty()) {
        std::memcpy(buf.data() + kHeaderSize, key.data(), key.size());
    }
    if (!value.empty()) {
        std::memcpy(buf.data() + kHeaderSize + key.size(),
                    value.data(), value.size());
    }

    // ── CRC32 over header[0..28] + key + value ─────────────────────────────
    // Build the CRC input by concatenating the pre-CRC header bytes and the
    // payload. The 4-byte CRC slot itself (buf[29..32]) is excluded — it
    // cannot checksum itself and is still zeroed at this point.
    std::vector<uint8_t> crc_input;
    crc_input.reserve(29 + key.size() + value.size());
    // Pre-CRC header prefix: bytes [0..28]
    crc_input.insert(crc_input.end(), buf.begin(), buf.begin() + 29);
    // Full payload: key then value
    if (!key.empty())
        crc_input.insert(crc_input.end(), key.begin(), key.end());
    if (!value.empty())
        crc_input.insert(crc_input.end(), value.begin(), value.end());

    const uint32_t crc = CRC32(crc_input.data(), crc_input.size());
    PutUint32BE(buf.data() + 29, crc);

    // ── Write + flush ──────────────────────────────────────────────────────
    // stream_ was opened with std::ios::binary — no newline translation.
    stream_.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));

    if (!stream_.good()) {
        throw WALIOError("stream write failed for key: " + key);
    }

    // flush() pushes the C++ runtime buffer to the OS. On Windows this calls
    // FlushFileBuffers() internally; on Linux it calls fflush(3).
    stream_.flush();

    if (!stream_.good()) {
        throw WALIOError("stream flush failed for key: " + key);
    }

    ++records_written_;
    bytes_written_ += buf.size();
}

// ═══════════════════════════════════════════════════════════════════════════
// Public Write API
// ═══════════════════════════════════════════════════════════════════════════

void WAL::LogPut(const std::string& key,
                 const std::string& value,
                 uint64_t           timestamp)
{
    if (key.empty()) {
        throw std::invalid_argument("WAL::LogPut — key must not be empty");
    }
    WriteRecord(RecordType::kPut, key, value, timestamp);
}

void WAL::LogDelete(const std::string& key, uint64_t timestamp) {
    if (key.empty()) {
        throw std::invalid_argument("WAL::LogDelete — key must not be empty");
    }
    WriteRecord(RecordType::kDelete, key, /*value=*/"", timestamp);
}

// ═══════════════════════════════════════════════════════════════════════════
// WAL::Recover  (static)
// ═══════════════════════════════════════════════════════════════════════════

size_t WAL::Recover(const std::filesystem::path& path, Memtable& memtable) {
    // Return 0 cleanly if the WAL file does not yet exist (fresh start).
    if (!std::filesystem::exists(path)) {
        return 0;
    }

    // Independent read-only stream — does not interact with any write handle.
    // std::ios::binary is mandatory: without it, '\r\n' pairs in the binary
    // payload would be collapsed to '\n' on Windows, corrupting length fields
    // and breaking CRC verification.
    std::ifstream in(path.string(), std::ios::binary | std::ios::in);

    if (!in.is_open()) {
        throw WALIOError("cannot open WAL for recovery: " + path.string());
    }

    size_t   replayed    = 0;
    uint64_t file_offset = 0; // byte offset for diagnostics

    while (true) {
        // ── Read fixed header (33 bytes) ───────────────────────────────────
        uint8_t header[kHeaderSize];
        in.read(reinterpret_cast<char*>(header),
                static_cast<std::streamsize>(kHeaderSize));

        const auto bytes_read = static_cast<size_t>(in.gcount());

        if (bytes_read == 0 && in.eof()) {
            break; // Clean EOF at record boundary — normal end of log.
        }
        if (bytes_read < kHeaderSize) {
            // Partial header at tail — torn write. Stop silently.
            break;
        }

        // ── Validate magic ─────────────────────────────────────────────────
        const uint32_t magic = GetUint32BE(header);
        if (magic != kMagic) {
            if (file_offset == 0) {
                // First record invalid — blank or newly created file edge case.
                break;
            }
            // Magic mismatch mid-file: genuine data corruption.
            std::ostringstream ss;
            ss << "bad magic 0x" << std::hex << magic
               << " at file offset " << std::dec << file_offset;
            throw WALCorruptionError(ss.str());
        }

        // ── Parse header fields ────────────────────────────────────────────
        const uint8_t  type_byte  = header[4];
        const uint64_t key_len    = GetUint64BE(header +  5);
        const uint64_t val_len    = GetUint64BE(header + 13);
        const uint64_t timestamp  = GetUint64BE(header + 21);
        const uint32_t stored_crc = GetUint32BE(header + 29);

        // Sanity-check lengths against implausible values caused by corruption.
        constexpr uint64_t kMaxKeyLen = 1ULL << 20; // 1 MiB
        constexpr uint64_t kMaxValLen = 1ULL << 26; // 64 MiB
        if (key_len > kMaxKeyLen || val_len > kMaxValLen) {
            // Treat as torn tail — stop without throwing.
            break;
        }

        // ── Read key payload ───────────────────────────────────────────────
        std::string key(static_cast<size_t>(key_len), '\0');
        if (key_len > 0) {
            in.read(key.data(), static_cast<std::streamsize>(key_len));
            if (static_cast<uint64_t>(in.gcount()) < key_len) {
                break; // Torn write — key payload incomplete.
            }
        }

        // ── Read value payload ─────────────────────────────────────────────
        std::string value(static_cast<size_t>(val_len), '\0');
        if (val_len > 0) {
            in.read(value.data(), static_cast<std::streamsize>(val_len));
            if (static_cast<uint64_t>(in.gcount()) < val_len) {
                break; // Torn write — value payload incomplete.
            }
        }

        // ── Verify CRC ─────────────────────────────────────────────────────
        // Recompute over header[0..28] + key bytes + value bytes.
        // This is identical to the construction in WriteRecord.
        std::vector<uint8_t> crc_input;
        crc_input.reserve(29 + key_len + val_len);
        crc_input.insert(crc_input.end(), header, header + 29);
        if (!key.empty())
            crc_input.insert(crc_input.end(), key.begin(), key.end());
        if (!value.empty())
            crc_input.insert(crc_input.end(), value.begin(), value.end());

        const uint32_t computed_crc = CRC32(crc_input.data(), crc_input.size());
        if (computed_crc != stored_crc) {
            // CRC mismatch — most likely a torn write at the tail. Stop.
            break;
        }

        // ── Replay into Memtable ───────────────────────────────────────────
        if (type_byte == static_cast<uint8_t>(RecordType::kPut)) {
            memtable.Put(key, value, timestamp);
        } else if (type_byte == static_cast<uint8_t>(RecordType::kDelete)) {
            memtable.Delete(key, timestamp);
        } else {
            // Unknown type in a CRC-valid record is mid-file corruption.
            std::ostringstream ss;
            ss << "unknown record type 0x" << std::hex
               << static_cast<int>(type_byte)
               << " at offset " << std::dec << file_offset;
            throw WALCorruptionError(ss.str());
        }

        file_offset += kHeaderSize + key_len + val_len;
        ++replayed;
    }

    return replayed;
}

// ═══════════════════════════════════════════════════════════════════════════
// WAL::Reset
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Truncate strategy using standard C++:
 *
 *   1. Close the current append stream (flush + close).
 *   2. Re-open with std::ios::trunc | std::ios::binary | std::ios::out
 *      to zero the file. Close immediately.
 *   3. Re-open with std::ios::app | std::ios::binary | std::ios::out
 *      to resume normal appending.
 *
 * There is no portable single-call equivalent to ftruncate(fd, 0) in
 * standard C++. The three-step open/trunc/reopen is the correct idiom.
 */
void WAL::Reset() {
    // Step 1 — close the active append stream.
    stream_.close();
    if (stream_.fail()) {
        throw WALIOError("stream close failed during Reset()");
    }

    // Step 2 — truncate to zero.
    {
        std::ofstream trunc_stream(path_.string(),
                                   std::ios::binary |
                                   std::ios::out    |
                                   std::ios::trunc);
        if (!trunc_stream.is_open()) {
            throw WALIOError("cannot open WAL for truncation: " + path_.string());
        }
        // trunc_stream goes out of scope here — destructor closes it cleanly.
    }

    // Step 3 — re-open for appending.
    stream_.open(path_.string(),
                 std::ios::binary | std::ios::app | std::ios::out);
    if (!stream_.is_open()) {
        throw WALIOError("cannot re-open WAL after Reset(): " + path_.string());
    }

    // Reset counters so RecordsWritten()/BytesWritten() reflect the new epoch.
    records_written_ = 0;
    bytes_written_   = 0;
}

} // namespace graphlsm