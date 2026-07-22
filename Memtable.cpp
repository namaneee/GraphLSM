/**
 * GraphLSM — Memtable.cpp
 * ─────────────────────────────────────────────────────────────────────────────
 * Skip List implementation for MVCC Memtable.
 * See Memtable.h for design rationale and complexity guarantees.
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include "Memtable.h"

#include <algorithm>
#include <cassert>
#include <cstring>   // std::memcpy
#include <stdexcept>

namespace graphlsm {

// ═══════════════════════════════════════════════════════════════════════════
// InternalKey — Encode / Decode
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Wire format (all multi-byte integers are BIG-ENDIAN for lexicographic
 * sortability if we ever use the raw bytes as a disk key):
 *
 *   [0..7]               : key_length as uint64_t big-endian
 *   [8..8+key_length-1]  : user_key bytes
 *   [8+key_length..+7]   : timestamp as uint64_t big-endian
 *
 * Total: 8 + key_length + 8 = key_length + 16 bytes
 */

namespace {

// Write a uint64_t in big-endian byte order into dst (must have 8 bytes).
void WriteUint64BE(uint8_t* dst, uint64_t value) noexcept {
    dst[0] = static_cast<uint8_t>((value >> 56) & 0xFF);
    dst[1] = static_cast<uint8_t>((value >> 48) & 0xFF);
    dst[2] = static_cast<uint8_t>((value >> 40) & 0xFF);
    dst[3] = static_cast<uint8_t>((value >> 32) & 0xFF);
    dst[4] = static_cast<uint8_t>((value >> 24) & 0xFF);
    dst[5] = static_cast<uint8_t>((value >> 16) & 0xFF);
    dst[6] = static_cast<uint8_t>((value >>  8) & 0xFF);
    dst[7] = static_cast<uint8_t>( value         & 0xFF);
}

uint64_t ReadUint64BE(const uint8_t* src) noexcept {
    return (static_cast<uint64_t>(src[0]) << 56)
         | (static_cast<uint64_t>(src[1]) << 48)
         | (static_cast<uint64_t>(src[2]) << 40)
         | (static_cast<uint64_t>(src[3]) << 32)
         | (static_cast<uint64_t>(src[4]) << 24)
         | (static_cast<uint64_t>(src[5]) << 16)
         | (static_cast<uint64_t>(src[6]) <<  8)
         | (static_cast<uint64_t>(src[7])      );
}

} // anonymous namespace

std::string InternalKey::Encode() const {
    const uint64_t key_len = static_cast<uint64_t>(user_key.size());
    const size_t   total   = 8 + user_key.size() + 8;

    std::string out(total, '\0');
    auto* buf = reinterpret_cast<uint8_t*>(out.data());

    WriteUint64BE(buf,          key_len);
    std::memcpy(buf + 8,        user_key.data(), user_key.size());
    WriteUint64BE(buf + 8 + user_key.size(), timestamp);

    return out;
}

bool InternalKey::Decode(const std::string& encoded, InternalKey& out) {
    constexpr size_t kMinSize = 8 + 0 + 8; // header + empty key + ts
    if (encoded.size() < kMinSize) return false;

    const auto* buf     = reinterpret_cast<const uint8_t*>(encoded.data());
    const uint64_t klen = ReadUint64BE(buf);

    if (encoded.size() < 8 + klen + 8) return false; // truncated

    out.user_key.assign(reinterpret_cast<const char*>(buf + 8), klen);
    out.timestamp = ReadUint64BE(buf + 8 + klen);
    return true;
}

// ═══════════════════════════════════════════════════════════════════════════
// Memtable — Construction & Destruction
// ═══════════════════════════════════════════════════════════════════════════

Memtable::Memtable()
    : head_(std::make_unique<SkipNode>(InternalKey{"", 0}, "", false, kMaxLevel))
    , current_max_level_(1)
    , size_(0)
    , size_bytes_(0)
    , rng_(std::random_device{}())
    , dist_(0.0, 1.0)
{
    // Head sentinel's forward array was already zero-filled by SkipNode ctor.
}

Memtable::~Memtable() {
    // Walk the level-0 chain and delete all nodes.
    // unique_ptr<SkipNode> head_ owns nothing beyond itself at construction;
    // the chain nodes were allocated with raw `new` inside InsertNode and
    // are owned logically by the list. We must free them explicitly here
    // to avoid leaking O(n) nodes.
    //
    // We do NOT recursively delete via unique_ptr chain because that causes
    // O(n) stack depth — instead we walk iteratively.
    SkipNode* cur = head_->forward[0];
    while (cur != nullptr) {
        SkipNode* next = cur->forward[0];
        delete cur;          // raw delete — these were allocated with raw new
        cur = next;
    }
    // head_ itself is freed by its unique_ptr.
}

// ═══════════════════════════════════════════════════════════════════════════
// Private — RandomLevel
// ═══════════════════════════════════════════════════════════════════════════

int Memtable::RandomLevel() const {
    int level = 1;
    while (level < kMaxLevel && dist_(rng_) < kLevelProbability) {
        ++level;
    }
    return level;
}

// ═══════════════════════════════════════════════════════════════════════════
// Private — FindPredecessors
// ═══════════════════════════════════════════════════════════════════════════

SkipNode* Memtable::FindPredecessors(
        const InternalKey&               target,
        std::array<SkipNode*, kMaxLevel>& update) const
{
    SkipNode* cur = head_.get();

    // Descend from highest active level to level 0.
    for (int lvl = current_max_level_ - 1; lvl >= 0; --lvl) {
        while (cur->forward[lvl] != nullptr &&
               cur->forward[lvl]->key < target)
        {
            cur = cur->forward[lvl];
        }
        update[lvl] = cur;
    }

    // cur is now the last node at level 0 whose key < target.
    // The candidate for an exact match is cur->forward[0].
    return cur->forward[0];
}

// ═══════════════════════════════════════════════════════════════════════════
// Private — InsertNode
// ═══════════════════════════════════════════════════════════════════════════

void Memtable::InsertNode(InternalKey  ikey,
                          std::string  value,
                          bool         is_tombstone)
{
    std::array<SkipNode*, kMaxLevel> update;
    update.fill(nullptr);

    SkipNode* candidate = FindPredecessors(ikey, update);

    // ── Exact match: overwrite in-place (WAL replay idempotency) ──────────
    if (candidate != nullptr && candidate->key == ikey) {
        // Adjust size delta for the replaced value.
        size_bytes_ -= candidate->value.size();
        candidate->value        = std::move(value);
        candidate->is_tombstone = is_tombstone;
        size_bytes_ += candidate->value.size();
        return;
    }

    // ── New entry ─────────────────────────────────────────────────────────
    const int new_level = RandomLevel();

    if (new_level > current_max_level_) {
        // Wire new levels to point from head sentinel.
        for (int lvl = current_max_level_; lvl < new_level; ++lvl) {
            update[lvl] = head_.get();
        }
        current_max_level_ = new_level;
    }

    // Allocate node with raw new; ownership is tracked by the list chain.
    // (We free in ~Memtable via iterative walk — see destructor.)
    auto* node = new SkipNode(ikey, std::move(value), is_tombstone, new_level);

    // Splice into each level.
    for (int lvl = 0; lvl < new_level; ++lvl) {
        node->forward[lvl]    = update[lvl]->forward[lvl];
        update[lvl]->forward[lvl] = node;
    }

    ++size_;
    // Approximate footprint: key + value + pointer array + overhead
    size_bytes_ += sizeof(SkipNode)
                +  node->key.user_key.size()
                +  node->value.size()
                +  sizeof(SkipNode*) * static_cast<size_t>(new_level);
}

// ═══════════════════════════════════════════════════════════════════════════
// Public Write API
// ═══════════════════════════════════════════════════════════════════════════

void Memtable::Put(const std::string& user_key,
                   const std::string& value,
                   uint64_t           timestamp)
{
    // Guard: timestamp must not collide with our internal tombstone sentinel.
    if (timestamp == kTombstoneTimestamp) {
        throw std::invalid_argument(
            "Memtable::Put — timestamp UINT64_MAX is reserved for tombstones");
    }
    InsertNode(InternalKey{user_key, timestamp}, value, /*is_tombstone=*/false);
}

void Memtable::Delete(const std::string& user_key, uint64_t timestamp)
{
    if (timestamp == kTombstoneTimestamp) {
        throw std::invalid_argument(
            "Memtable::Delete — timestamp UINT64_MAX is reserved internally");
    }
    // Tombstone: value is empty string, is_tombstone = true.
    InsertNode(InternalKey{user_key, timestamp}, /*value=*/"", /*is_tombstone=*/true);
}

// ═══════════════════════════════════════════════════════════════════════════
// Private — FindSnapshotNode
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Algorithm:
 *
 * We want the node with the LARGEST timestamp ≤ read_timestamp for user_key.
 *
 * Because InternalKey orders by (user_key ASC, timestamp DESC), the first
 * node we encounter for a given user_key has the LARGEST timestamp.
 *
 * Strategy:
 *   1. Seek to the InternalKey {user_key, UINT64_MAX} — the "maximum" key
 *      for this user_key under our ordering (since timestamp DESC means
 *      UINT64_MAX sorts FIRST).
 *   2. FindPredecessors places us just before this position.
 *   3. The candidate (forward[0]) will be the first node with this user_key
 *      (i.e., highest timestamp). Walk forward through matching user_key nodes
 *      until we find timestamp ≤ read_timestamp.
 *
 * Why seek to UINT64_MAX?
 *   Under (user_key ASC, timestamp DESC):
 *     {user_key, UINT64_MAX} < {user_key, T} only when UINT64_MAX > T,
 *     which means {user_key, UINT64_MAX} is the smallest InternalKey for
 *     this user_key (it sorts FIRST for that user_key). So FindPredecessors
 *     leaves us pointing at the very first version — the newest one.
 */
const SkipNode*
Memtable::FindSnapshotNode(const std::string& user_key,
                           uint64_t           read_timestamp) const
{
    // Sentinel target: positions us just before the first entry for user_key.
    InternalKey seek_target{user_key, UINT64_MAX};

    std::array<SkipNode*, kMaxLevel> update;
    update.fill(nullptr);

    // FindPredecessors const-casts internally — safe because we don't mutate.
    SkipNode* cur = head_.get();
    for (int lvl = current_max_level_ - 1; lvl >= 0; --lvl) {
        while (cur->forward[lvl] != nullptr &&
               cur->forward[lvl]->key < seek_target)
        {
            cur = cur->forward[lvl];
        }
    }

    // Walk level-0 forward from cur to find the first matching timestamp.
    const SkipNode* node = cur->forward[0];

    while (node != nullptr && node->key.user_key == user_key) {
        // Timestamps are DESC, so the first one ≤ read_timestamp is the answer.
        if (node->key.timestamp <= read_timestamp) {
            return node;
        }
        node = node->forward[0];
    }

    return nullptr; // No version ≤ read_timestamp exists.
}

// ═══════════════════════════════════════════════════════════════════════════
// Public Read API
// ═══════════════════════════════════════════════════════════════════════════

std::optional<std::string>
Memtable::Get(const std::string& user_key, uint64_t read_timestamp) const
{
    const SkipNode* node = FindSnapshotNode(user_key, read_timestamp);

    if (node == nullptr)        return std::nullopt; // key never written
    if (node->is_tombstone)     return std::nullopt; // deleted at this version
    return node->value;
}

// ═══════════════════════════════════════════════════════════════════════════
// Iteration — GetAllEntries (flush pipeline)
// ═══════════════════════════════════════════════════════════════════════════

std::vector<Memtable::Entry> Memtable::GetAllEntries() const {
    std::vector<Entry> result;
    result.reserve(size_);

    const SkipNode* cur = head_->forward[0];
    while (cur != nullptr) {
        result.push_back(Entry{cur->key, cur->value, cur->is_tombstone});
        cur = cur->forward[0];
    }

    return result;
}

// ═══════════════════════════════════════════════════════════════════════════
// Capacity & Metrics
// ═══════════════════════════════════════════════════════════════════════════

size_t Memtable::ApproximateSizeBytes() const noexcept {
    return size_bytes_;
}

} // namespace graphlsm