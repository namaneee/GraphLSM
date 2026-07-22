// TimeTravel.h
#ifndef TIMETRAVEL_H
#define TIMETRAVEL_H

#include <cstdint>
#include <vector>
#include <utility>
#include <unordered_map>
#include <unordered_set>

namespace graphlsm {

// Forward-declare types
using NodeId = uint64_t;
using Timestamp = uint64_t;
using Edge = std::pair<NodeId, NodeId>;

// Minimal GraphDB interface that a Phase-2 GraphDB should implement.
// TemporalGraphView and diff utilities depend only on these methods.
// Implementations must follow MVCC semantics: queries at target_ts
// must return the newest entry with ts <= target_ts; tombstone means absent.
class IGraphDB {
public:
    virtual ~IGraphDB() = default;

    // Return all node ids that have ever existed (across timestamps).
    virtual std::vector<NodeId> ListAllNodeIDs() const = 0;

    // Return all edges (from,to) that have ever existed (across timestamps).
    virtual std::vector<Edge> ListAllEdges() const = 0;

    // MVCC query: whether node exists at target_ts.
    virtual bool NodeExistsAt(NodeId node, Timestamp target_ts) const = 0;

    // MVCC query: whether edge exists at target_ts.
    virtual bool EdgeExistsAt(NodeId from, NodeId to, Timestamp target_ts) const = 0;
};

// Snapshot / Temporal view bound to a GraphDB and a fixed timestamp.
// Provides convenience methods to inspect the historical graph state.
class TemporalGraphView {
public:
    TemporalGraphView(const IGraphDB& db, Timestamp target_ts);

    // Node existence at snapshot
    bool NodeExistsAt(NodeId node) const;

    // Edge existence at snapshot (directed)
    bool EdgeExistsAt(NodeId from, NodeId to) const;

    // Outgoing neighbors of node at snapshot (only nodes that exist at snapshot)
    std::vector<NodeId> GetNeighborsAt(NodeId node) const;

    // Run Tarjan's SCC algorithm on the snapshot graph and return SCCs that
    // represent cycles: either size > 1 or a self-loop.
    std::vector<std::vector<NodeId>> FindCyclesAt() const;

    // Graph diff between two timestamps ts1 < ts2.
    struct GraphDiff {
        std::vector<NodeId> added_nodes;
        std::vector<NodeId> removed_nodes;
        std::vector<Edge> added_edges;
        std::vector<Edge> removed_edges;
    };

    // Compute diff: what changed from ts1 to ts2 (ts1 < ts2).
    static GraphDiff GetGraphDiff(const IGraphDB& db, Timestamp ts1, Timestamp ts2);

private:
    const IGraphDB& db_;
    Timestamp ts_;

    // Helper to build adjacency list for nodes present at ts_
    void buildAdjacency(std::unordered_map<NodeId, std::vector<NodeId>>& out_adj,
                        std::unordered_set<NodeId>& out_nodes) const;
};

} // namespace graphlsm

#endif // TIMETRAVEL_H
