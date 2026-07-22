// ============================================================================
// GraphLayer.h — Phase 2: Graph Abstraction Layer
// GraphLSM Project
//
// This header defines:
//   - IKeyValueStore  : abstract bridge to the Phase 1 LSM engine
//   - GraphDB         : graph operations + Tarjan's SCC over the LSM layer
//
// Key encoding contract:
//   Node presence  : "v:<node_id>"        → value ""
//   Directed edge  : "e:<from>:<to>"      → value ""
//   Deletion       : written as a tombstone via IKeyValueStore::Delete()
//
// Node ID restriction: node IDs MUST NOT contain the ':' character.
//   Violation is caught at AddNode/AddEdge time via ValidateNodeId().
//
// Platform: Windows/MinGW — C++17, no POSIX, no platform-specific headers.
// ============================================================================

#pragma once

#include <string>
#include <vector>
#include <optional>
#include <utility>
#include <cstdint>
#include <atomic>
#include <unordered_map>
#include <stack>
#include <algorithm>
#include <stdexcept>

// ============================================================================
// IKeyValueStore — abstract key-value store interface.
//
// GraphDB talks exclusively through this interface, making it possible to:
//   (a) Swap in the Phase 1 LSM engine for production.
//   (b) Use an in-memory mock in unit tests.
//
// MVCC contract:
//   Every Put/Delete carries a uint64_t timestamp. Reads use a read_timestamp
//   parameter; the store returns the latest version whose write timestamp is
//   <= read_timestamp. A tombstone causes Get/Scan to return nullopt/omit.
// ============================================================================
class IKeyValueStore {
public:
    virtual ~IKeyValueStore() = default;

    // Write key → value at the given write timestamp.
    // Timestamps must be strictly increasing across all writes to the store.
    virtual void Put(const std::string& key,
                     const std::string& value,
                     uint64_t           write_timestamp) = 0;

    // Write a deletion tombstone for key at the given write timestamp.
    // After this call, Get(key, ts >= write_timestamp) returns nullopt.
    virtual void Delete(const std::string& key,
                        uint64_t           write_timestamp) = 0;

    // Point lookup: return the value of 'key' at the latest version whose
    // write timestamp is <= read_timestamp, or nullopt if absent/tombstoned.
    virtual std::optional<std::string> Get(const std::string& key,
                                           uint64_t read_timestamp) const = 0;

    // Range scan: return all (key, value) pairs where key.starts_with(prefix)
    // and the latest version of that key at read_timestamp is NOT a tombstone.
    // Results must be returned in lexicographic key order.
    virtual std::vector<std::pair<std::string, std::string>>
        Scan(const std::string& prefix, uint64_t read_timestamp) const = 0;

    // Flush any in-memory data to durable storage.
    // For LSM engines, this triggers a Memtable → SSTable flush.
    // May be a no-op for fully in-memory store implementations.
    virtual void Flush() = 0;
};

// ============================================================================
// Type aliases for Tarjan's SCC output.
// ============================================================================
using SCC     = std::vector<std::string>;  // one strongly connected component
using SCCList = std::vector<SCC>;          // all SCCs in a graph

// ============================================================================
// GraphDB — directed graph database backed by an IKeyValueStore.
//
// All graph state (nodes, edges) lives inside the key-value store using the
// encoded key scheme described in the file header.  GraphDB manages its own
// monotonically increasing write timestamp via an atomic counter, ensuring
// each mutation gets a unique MVCC version.
//
// Thread safety: GraphDB is NOT thread-safe.  Concurrent writes require
// external synchronisation (planned for Phase 3).
// ============================================================================
class GraphDB {
public:
    // Construct a GraphDB.  'store' must outlive this GraphDB instance.
    explicit GraphDB(IKeyValueStore* store);

    ~GraphDB() = default;

    // Non-copyable (atomic write clock cannot be copied meaningfully).
    GraphDB(const GraphDB&)            = delete;
    GraphDB& operator=(const GraphDB&) = delete;

    // Movable.
    GraphDB(GraphDB&&)                 = default;
    GraphDB& operator=(GraphDB&&)      = default;

    // -----------------------------------------------------------------------
    // Graph mutation operations
    // -----------------------------------------------------------------------

    // Register a node in the graph.  Idempotent (re-adding is a no-op).
    // Throws std::invalid_argument if node_id contains ':'.
    void AddNode(const std::string& node_id);

    // Add a directed edge from_node → to_node.
    // Both nodes are implicitly created if they do not already exist.
    // Throws std::invalid_argument if either node ID contains ':'.
    void AddEdge(const std::string& from_node, const std::string& to_node);

    // Remove a node and ALL of its outgoing edges.
    // Incoming edges from other nodes are NOT automatically cleaned up
    // (they will be filtered out during SCC traversal since the node
    //  no longer exists).  Full incoming-edge cleanup is planned for Phase 3.
    // Throws std::invalid_argument if node_id contains ':'.
    void RemoveNode(const std::string& node_id);

    // Remove a single directed edge from_node → to_node.
    // Throws std::invalid_argument if either node ID contains ':'.
    void RemoveEdge(const std::string& from_node, const std::string& to_node);

    // -----------------------------------------------------------------------
    // Graph query operations
    // -----------------------------------------------------------------------

    // Return all live node IDs in the graph (sorted lexicographically).
    std::vector<std::string> GetAllNodes() const;

    // Return all direct successors (outgoing neighbours) of node_id.
    // Returns an empty vector if node_id does not exist.
    std::vector<std::string> GetNeighbors(const std::string& node_id) const;

    // Return true iff the node exists and has not been deleted.
    bool NodeExists(const std::string& node_id) const;

    // Return true iff the directed edge from_node → to_node exists.
    bool EdgeExists(const std::string& from_node,
                    const std::string& to_node) const;

    // -----------------------------------------------------------------------
    // Storage control
    // -----------------------------------------------------------------------

    // Flush the underlying key-value store to durable storage.
    // For the Phase 1 LSM engine this triggers a Memtable → SSTable write.
    void Flush();

    // -----------------------------------------------------------------------
    // Graph algorithms
    // -----------------------------------------------------------------------

    // Compute all Strongly Connected Components using Tarjan's algorithm.
    //
    // Implementation: iterative DFS using explicit std::stack<Frame> to store
    // discovery state (disc/low maps, on-stack flag map) — avoids call-stack
    // overflow for large graphs and satisfies the "STL containers for DFS
    // state" requirement.
    //
    // Returns SCCs in reverse topological order of the condensation DAG.
    // Nodes within each SCC appear in the order they were popped off the
    // Tarjan stack (reverse DFS finish order).
    SCCList ComputeSCC() const;

    // -----------------------------------------------------------------------
    // Key encoding utilities (public for testability)
    // -----------------------------------------------------------------------

    // "v:<node_id>"
    static std::string NodeKey(const std::string& node_id);

    // "e:<from>:<to>"
    static std::string EdgeKey(const std::string& from_node,
                                const std::string& to_node);

    // "e:<from>:"  — prefix used to scan all outgoing edges of from_node
    static std::string EdgeScanPrefix(const std::string& from_node);

    // Extract node_id from a "v:<node_id>" key.
    // Throws std::invalid_argument on malformed input.
    static std::string ParseNodeKey(const std::string& raw_key);

    // Extract to_node from an "e:<from>:<to>" key given from_node.
    // Throws std::invalid_argument on malformed input.
    static std::string ParseEdgeDest(const std::string& raw_key,
                                     const std::string& from_node);

private:
    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    // Enforce no ':' in node IDs.  Throws std::invalid_argument on violation.
    static void ValidateNodeId(const std::string& node_id);

    // Atomically generate and return the next write timestamp.
    uint64_t NextTimestamp() noexcept;

    // -----------------------------------------------------------------------
    // Tarjan's algorithm internal state (scoped to ComputeSCC)
    // -----------------------------------------------------------------------

    // One frame on the iterative DFS call stack.
    struct TarjanFrame {
        std::string              node;          // the node being explored
        std::vector<std::string> neighbors;     // out-neighbours (fetched once)
        size_t                   neighbor_idx;  // next unprocessed neighbour index
    };

    // -----------------------------------------------------------------------
    // Constants
    // -----------------------------------------------------------------------

    // Key-space prefixes
    static constexpr const char* NODE_PREFIX = "v:";
    static constexpr const char* EDGE_PREFIX = "e:";

    // Read timestamp for all queries: UINT64_MAX → always read the latest
    // committed version, regardless of when it was written.
    static constexpr uint64_t READ_LATEST = UINT64_MAX;

    // -----------------------------------------------------------------------
    // Data members
    // -----------------------------------------------------------------------
    IKeyValueStore*       store_;     // non-owning; caller manages lifetime
    std::atomic<uint64_t> write_ts_;  // monotonically increasing write clock
};
