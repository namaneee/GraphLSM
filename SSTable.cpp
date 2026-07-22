/**
 * GraphLSM — SSTable.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * SSTableWriter, SSTableReader, and FlushMemtableToSSTable.
 *
 * All file I/O uses std::fstream with std::ios::binary — zero POSIX syscalls.
 * path.string() used everywhere to avoid wchar_t* issues on MinGW / Windows.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "SSTable.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <sstream>

namespace graphlsm {

// ═══════════════════════════════════════════════════════════════════════════
// Internal helpers  (anonymous namespace — not exported)
// ═══════════════════════════════════════════════════════════════════════════

namespace {

// ── Big-endian serialisation ─────────────────────────────────────────────────
// Duplicated from WAL.cpp's anonymous namespace to keep each TU self-contained.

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

// ── ofstream write helper ─────────────────────────────────────────────────────

void OfsWrite(std::ofstream&  out,
              const void*     buf,
              size_t          n,
              uint64_t&       offset)
{
    out.write(static_cast<const char*>(buf),
              static_cast<std::streamsize>(n));
    if (!out.good()) throw SSTableIOError("write failed");
    offset += static_cast<uint64_t>(n);
}

// ── ifstream read helper ──────────────────────────────────────────────────────

[[nodiscard]] bool IfsReadExact(std::ifstream& in, void* buf, size_t n) noexcept {
    in.read(static_cast<char*>(buf), static_cast<std::streamsize>(n));
    return static_cast<size_t>(in.gcount()) == n;
}

// ── Data record I/O ───────────────────────────────────────────────────────────
//
// On-disk data record format (see SSTable.h for full spec):
//   [0..7]   user_key_len  (uint64_t BE)
//   [8..15]  value_len     (uint64_t BE)
//   [16..23] timestamp     (uint64_t BE)
//   [24]     flags         (bit 0 = is_tombstone)
//   [25..]   user_key bytes
//   [25+K..] value bytes
//
// Fixed header = 25 bytes.

constexpr size_t kRecordHdrSize = 25u;

void WriteOneRecord(std::ofstream&          out,
                    const Memtable::Entry&  entry,
                    uint64_t&               offset)
{
    uint8_t hdr[kRecordHdrSize];
    PutUint64BE(hdr,       static_cast<uint64_t>(entry.key.user_key.size()));
    PutUint64BE(hdr + 8,   static_cast<uint64_t>(entry.value.size()));
    PutUint64BE(hdr + 16,  entry.key.timestamp);
    hdr[24] = entry.is_tombstone ? 0x01u : 0x00u;

    OfsWrite(out, hdr, kRecordHdrSize, offset);

    if (!entry.key.user_key.empty())
        OfsWrite(out, entry.key.user_key.data(),
                 entry.key.user_key.size(), offset);
    if (!entry.value.empty())
        OfsWrite(out, entry.value.data(), entry.value.size(), offset);
}

[[nodiscard]] bool ReadOneRecord(std::ifstream& in, Memtable::Entry& out_entry) {
    uint8_t hdr[kRecordHdrSize];
    if (!IfsReadExact(in, hdr, kRecordHdrSize)) return false;

    const uint64_t key_len    = GetUint64BE(hdr);
    const uint64_t val_len    = GetUint64BE(hdr + 8);
    const uint64_t timestamp  = GetUint64BE(hdr + 16);
    const bool     is_tomb    = (hdr[24] & 0x01u) != 0u;

    // Sanity bounds to avoid runaway allocation on format errors.
    constexpr uint64_t kMaxLen = 1ULL << 26; // 64 MiB
    if (key_len > kMaxLen || val_len > kMaxLen) return false;

    std::string user_key(static_cast<size_t>(key_len), '\0');
    if (key_len > 0 &&
        !IfsReadExact(in, user_key.data(), static_cast<size_t>(key_len)))
        return false;

    std::string value(static_cast<size_t>(val_len), '\0');
    if (val_len > 0 &&
        !IfsReadExact(in, value.data(), static_cast<size_t>(val_len)))
        return false;

    out_entry.key          = InternalKey{std::move(user_key), timestamp};
    out_entry.value        = std::move(value);
    out_entry.is_tombstone = is_tomb;
    return true;
}

} // anonymous namespace

// ═══════════════════════════════════════════════════════════════════════════
// SSTableWriter
// ═══════════════════════════════════════════════════════════════════════════

SSTableWriter::SSTableWriter(const std::filesystem::path& path,
                               size_t expected_entries,
                               int    bloom_bits_per_key,
                               size_t index_sparsity)
    : path_(path)
    , out_(path.string(),
           std::ios::binary | std::ios::out | std::ios::trunc)
    , bloom_(expected_entries, bloom_bits_per_key)
    , index_sparsity_(std::max<size_t>(1, index_sparsity))
    , records_added_(0)
    , current_offset_(0)
    , finished_(false)
{
    if (!out_.is_open()) {
        throw SSTableIOError("cannot create file: " + path.string());
    }
}

// ─── SSTableWriter::Add ───────────────────────────────────────────────────────

void SSTableWriter::Add(const Memtable::Entry& entry) {
    if (finished_) {
        throw std::logic_error("SSTableWriter::Add called after Finish()");
    }

    // ── Bloom filter ────────────────────────────────────────────────────────
    // Deduplicate on user_key: multiple versions of the same key should
    // count as ONE logical key in the filter to achieve the correct FPR.
    if (entry.key.user_key != last_bloom_key_) {
        bloom_.Add(entry.key.user_key);
        last_bloom_key_ = entry.key.user_key;
    }

    // ── Sparse index ────────────────────────────────────────────────────────
    // Record an index entry for the FIRST record of each sparsity block.
    // current_offset_ is the offset of THIS record (before we write it).
    if (records_added_ % index_sparsity_ == 0) {
        index_entries_.push_back({entry.key.user_key, current_offset_});
    }

    // ── Write data record ───────────────────────────────────────────────────
    WriteOneRecord(out_, entry, current_offset_);
    ++records_added_;
}

// ─── SSTableWriter::Finish ────────────────────────────────────────────────────

uint64_t SSTableWriter::Finish() {
    if (finished_) {
        throw std::logic_error("SSTableWriter::Finish() called twice");
    }
    finished_ = true;

    // ── Index block ─────────────────────────────────────────────────────────
    // Layout: [num_entries : 8B BE]
    //         For each entry: [key_len : 8B BE] [file_offset : 8B BE] [key bytes]

    const uint64_t index_offset = current_offset_;

    {
        uint8_t count_buf[8];
        PutUint64BE(count_buf,
                    static_cast<uint64_t>(index_entries_.size()));
        OfsWrite(out_, count_buf, 8, current_offset_);

        for (const auto& ie : index_entries_) {
            uint8_t ehdr[16];
            PutUint64BE(ehdr,     static_cast<uint64_t>(ie.user_key.size()));
            PutUint64BE(ehdr + 8, ie.file_offset);
            OfsWrite(out_, ehdr, 16, current_offset_);
            if (!ie.user_key.empty())
                OfsWrite(out_, ie.user_key.data(),
                         ie.user_key.size(), current_offset_);
        }
    }

    const uint64_t index_size = current_offset_ - index_offset;

    // ── Filter block ─────────────────────────────────────────────────────────
    // Serialised BloomFilter bytes (see BloomFilter.h format).

    const uint64_t filter_offset = current_offset_;

    {
        const auto filter_bytes = bloom_.Serialise();
        OfsWrite(out_, filter_bytes.data(),
                 filter_bytes.size(), current_offset_);
    }

    const uint64_t filter_size = current_offset_ - filter_offset;

    // ── Footer  (40 bytes) ───────────────────────────────────────────────────
    // [index_offset(8)] [index_size(8)] [filter_offset(8)] [filter_size(8)]
    // [magic(8) = "GRAPHLSM"]

    {
        constexpr uint64_t kMagic = 0x47524150484C534DULL; // "GRAPHLSM"
        uint8_t footer[40];
        PutUint64BE(footer,      index_offset);
        PutUint64BE(footer + 8,  index_size);
        PutUint64BE(footer + 16, filter_offset);
        PutUint64BE(footer + 24, filter_size);
        PutUint64BE(footer + 32, kMagic);
        OfsWrite(out_, footer, 40, current_offset_);
    }

    out_.flush();
    if (!out_.good()) throw SSTableIOError("final flush failed");
    out_.close();

    return current_offset_; // total file size
}

// ═══════════════════════════════════════════════════════════════════════════
// SSTableReader::Open
// ═══════════════════════════════════════════════════════════════════════════

std::unique_ptr<SSTableReader>
SSTableReader::Open(const std::filesystem::path& path) {
    // Use path.string() — avoids wchar_t* on MinGW.
    std::ifstream in(path.string(), std::ios::binary | std::ios::in);
    if (!in.is_open()) {
        throw SSTableIOError("cannot open: " + path.string());
    }

    // ── Measure file size ───────────────────────────────────────────────────
    in.seekg(0, std::ios::end);
    if (!in.good()) throw SSTableIOError("seekg(end) failed: " + path.string());
    const auto file_size = static_cast<uint64_t>(in.tellg());

    if (file_size < kFooterSize) {
        throw SSTableFormatError("file too small to contain footer: " +
                                 path.string());
    }

    // ── Read footer ─────────────────────────────────────────────────────────
    in.seekg(static_cast<std::streamoff>(file_size - kFooterSize));
    uint8_t footer_buf[kFooterSize];
    if (!IfsReadExact(in, footer_buf, kFooterSize)) {
        throw SSTableIOError("short footer read: " + path.string());
    }

    const uint64_t index_offset  = GetUint64BE(footer_buf);
    const uint64_t index_size    = GetUint64BE(footer_buf + 8);
    const uint64_t filter_offset = GetUint64BE(footer_buf + 16);
    const uint64_t filter_size   = GetUint64BE(footer_buf + 24);
    const uint64_t magic         = GetUint64BE(footer_buf + 32);

    if (magic != kMagic) {
        std::ostringstream ss;
        ss << "invalid magic 0x" << std::hex << magic
           << " in: " << path.string();
        throw SSTableFormatError(ss.str());
    }

    // Basic bounds check: blocks must fit within the file.
    if (index_offset  + index_size  > file_size ||
        filter_offset + filter_size > file_size)
    {
        throw SSTableFormatError("block offsets out of range: " + path.string());
    }

    // Construct reader (private default ctor).
    auto reader = std::unique_ptr<SSTableReader>(new SSTableReader());
    reader->path_               = path;
    reader->index_block_offset_ = index_offset;

    // ── Read index block ────────────────────────────────────────────────────
    if (index_size >= 8u) {
        in.seekg(static_cast<std::streamoff>(index_offset));

        uint8_t count_buf[8];
        if (!IfsReadExact(in, count_buf, 8)) {
            throw SSTableIOError("cannot read index entry count");
        }
        const uint64_t num_entries = GetUint64BE(count_buf);

        reader->index_.reserve(static_cast<size_t>(num_entries));
        for (uint64_t i = 0; i < num_entries; ++i) {
            uint8_t ehdr[16]; // key_len(8) + file_offset(8)
            if (!IfsReadExact(in, ehdr, 16)) {
                throw SSTableIOError("truncated index entry header");
            }
            const uint64_t key_len     = GetUint64BE(ehdr);
            const uint64_t file_offset = GetUint64BE(ehdr + 8);

            constexpr uint64_t kMaxKeyLen = 1ULL << 20; // 1 MiB
            if (key_len > kMaxKeyLen) {
                throw SSTableFormatError("implausible index key length");
            }

            std::string user_key(static_cast<size_t>(key_len), '\0');
            if (key_len > 0 &&
                !IfsReadExact(in, user_key.data(), static_cast<size_t>(key_len)))
            {
                throw SSTableIOError("truncated index key bytes");
            }

            reader->index_.push_back({std::move(user_key), file_offset});
        }
    }

    // ── Read filter block ───────────────────────────────────────────────────
    if (filter_size >= 13u) { // minimum valid BloomFilter serialisation
        in.seekg(static_cast<std::streamoff>(filter_offset));
        std::vector<uint8_t> filter_data(static_cast<size_t>(filter_size));
        if (!IfsReadExact(in, filter_data.data(), filter_data.size())) {
            throw SSTableIOError("truncated filter block");
        }
        reader->bloom_ = std::make_unique<BloomFilter>(
            BloomFilter::FromBytes(filter_data.data(), filter_data.size())
        );
    } else {
        // Empty SSTable or filter block smaller than minimum: create a
        // trivially-empty filter that returns false for all keys.
        reader->bloom_ = std::make_unique<BloomFilter>(0);
    }

    return reader;
}

// ═══════════════════════════════════════════════════════════════════════════
// SSTableReader::MayContain
// ═══════════════════════════════════════════════════════════════════════════

bool SSTableReader::MayContain(const std::string& user_key) const {
    return bloom_->MayContain(user_key);
}

// ═══════════════════════════════════════════════════════════════════════════
// SSTableReader::Get
// ═══════════════════════════════════════════════════════════════════════════

std::optional<std::string>
SSTableReader::Get(const std::string& user_key, uint64_t read_timestamp) const {
    // ── Step 1: Bloom filter probe (in-memory, no I/O) ──────────────────────
    if (!bloom_->MayContain(user_key)) {
        return std::nullopt;
    }

    // ── Step 2: Binary search in-memory index on user_key ───────────────────
    // Find the last index entry where entry.user_key ≤ target user_key.
    // std::upper_bound returns the first entry where entry.user_key > target.
    // Going back one gives us the seek position.
    auto it = std::upper_bound(
        index_.begin(), index_.end(), user_key,
        [](const std::string& key, const IndexEntry& entry) {
            return key < entry.user_key;
        }
    );

    if (it == index_.begin()) {
        // user_key is lexicographically before all index entries.
        // It cannot exist in this SSTable (data is sorted).
        return std::nullopt;
    }
    --it; // last index entry where user_key ≤ target

    const uint64_t seek_offset = it->file_offset;

    // ── Step 3: Seek and scan ────────────────────────────────────────────────
    // Open a fresh ifstream per Get() call — simple, portable, no shared
    // file-descriptor state. The index + bloom filter catch most misses
    // before we reach this point, so the open overhead is amortised.
    std::ifstream in(path_.string(), std::ios::binary | std::ios::in);
    if (!in.is_open()) {
        throw SSTableIOError("cannot open for Get(): " + path_.string());
    }
    in.seekg(static_cast<std::streamoff>(seek_offset));

    Memtable::Entry entry;
    while (in.good() &&
           static_cast<uint64_t>(in.tellg()) < index_block_offset_)
    {
        if (!ReadOneRecord(in, entry)) break;

        const std::string& rkey = entry.key.user_key;

        if (rkey > user_key) {
            // Passed the target — key not present.
            break;
        }
        if (rkey < user_key) {
            // We overshot backwards due to sparse index — keep scanning.
            continue;
        }

        // rkey == user_key.
        // Records for the same user_key are in timestamp DESC order,
        // so the first one with timestamp ≤ read_timestamp is the answer.
        if (entry.key.timestamp <= read_timestamp) {
            if (entry.is_tombstone) return std::nullopt;
            return entry.value;
        }
        // This version is too new (timestamp > read_timestamp).
        // Continue: next record for user_key has a smaller timestamp.
    }

    return std::nullopt;
}

// ═══════════════════════════════════════════════════════════════════════════
// SSTableReader::GetAllEntries
// ═══════════════════════════════════════════════════════════════════════════

std::vector<Memtable::Entry> SSTableReader::GetAllEntries() const {
    std::ifstream in(path_.string(), std::ios::binary | std::ios::in);
    if (!in.is_open()) {
        throw SSTableIOError("cannot open for GetAllEntries(): " + path_.string());
    }
    in.seekg(0);

    std::vector<Memtable::Entry> result;

    Memtable::Entry entry;
    while (in.good() &&
           static_cast<uint64_t>(in.tellg()) < index_block_offset_)
    {
        if (!ReadOneRecord(in, entry)) break;
        result.push_back(entry);
    }

    return result;
}

// ═══════════════════════════════════════════════════════════════════════════
// FlushMemtableToSSTable
// ═══════════════════════════════════════════════════════════════════════════

uint64_t FlushMemtableToSSTable(const Memtable&               memtable,
                                 const std::filesystem::path&  path,
                                 int                           bloom_bits_per_key,
                                 size_t                        index_sparsity)
{
    // Pass exact entry count for right-sized Bloom filter.
    SSTableWriter writer(path,
                         memtable.NumEntries(),
                         bloom_bits_per_key,
                         index_sparsity);

    // GetAllEntries() returns entries in (user_key ASC, timestamp DESC) order —
    // exactly the order SSTableWriter::Add() requires.
    for (const auto& entry : memtable.GetAllEntries()) {
        writer.Add(entry);
    }

    return writer.Finish();
}

} // namespace graphlsm