// ============================================================================
// GraphLayer.cpp — Phase 2: Graph Abstraction Layer Implementation
// GraphLSM Project
//
// Platform: Windows/MinGW — C++17, standard headers only.
// ============================================================================

#include "GraphLayer.h"

#include <sstream>
#include <cassert>
#include <limits>
#include <stdexcept>

// ============================================================================
// GraphDB — constructor
// ============================================================================

GraphDB::GraphDB(IKeyValueStore* store)
    : store_(store)
    , write_ts_(1)  // timestamps start at 1; 0 is reserved as "before all writes"
{
    if (!store_) {
        throw std::invalid_argument("GraphDB: store pointer must not be null");
    }
}

// ============================================================================
// Key encoding utilities
// ============================================================================

std::string GraphDB::NodeKey(const std::string& node_id) {
    // "v:<node_id>"
    std::string key;
    key.reserve(2 + node_id.size());
    key += NODE_PREFIX;   // "v:"
    key += node_id;
    return key;
}

std::string GraphDB::EdgeKey(const std::string& from_node,
                              const std::string& to_node)
{
    // "e:<from>:<to>"
    std::string key;
    key.reserve(2 + from_node.size() + 1 + to_node.size());
    key += EDGE_PREFIX;   // "e:"
    key += from_node;
    key += ':';
    key += to_node;
    return key;
}

std::string GraphDB::EdgeScanPrefix(const std::string& from_node) {
    // "e:<from>:"  — prefix for scanning all outgoing edges of from_node
    std::string prefix;
    prefix.reserve(2 + from_node.size() + 1);
    prefix += EDGE_PREFIX;  // "e:"
    prefix += from_node;
    prefix += ':';
    return prefix;
}

std::string GraphDB::ParseNodeKey(const std::string& raw_key) {
    // raw_key == "v:<node_id>"
    // NODE_PREFIX = "v:"  (length 2)
    constexpr size_t PREFIX_LEN = 2;
    if (raw_key.size() < PREFIX_LEN || raw_key.substr(0, PREFIX_LEN) != NODE_PREFIX) {
        throw std::invalid_argument(
            "ParseNodeKey: key does not start with 'v:': " + raw_key);
    }
    return raw_key.substr(PREFIX_LEN);
}

std::string GraphDB::ParseEdgeDest(const std::string& raw_key,
                                    const std::string& from_node)
{
    // raw_key == "e:<from>:<to>"
    // prefix  == "e:<from>:"
    const std::string prefix = EdgeScanPrefix(from_node);
    if (raw_key.size() < prefix.size() ||
        raw_key.substr(0, prefix.size()) != prefix)
    {
        throw std::invalid_argument(
            "ParseEdgeDest: key '" + raw_key +
            "' does not start with prefix '" + prefix + "'");
    }
    return raw_key.substr(prefix.size());
}

// ============================================================================
// Internal helpers
// ============================================================================

void GraphDB::ValidateNodeId(const std::string& node_id) {
    if (node_id.empty()) {
        throw std::invalid_argument("GraphDB: node_id must not be empty");
    }
    if (node_id.find(':') != std::string::npos) {
        throw std::invalid_argument(
            "GraphDB: node_id '" + node_id +
            "' contains ':' which is reserved for key encoding");
    }
}

uint64_t GraphDB::NextTimestamp() noexcept {
    // Relaxed ordering is safe here: each call to NextTimestamp() within a
    // single-threaded GraphDB will still produce a strictly increasing value
    // because fetch_add returns the previous value and we do not cache it.
    return write_ts_.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// Graph mutation operations
// ============================================================================

void GraphDB::AddNode(const std::string& node_id) {
    ValidateNodeId(node_id);
    // Write: "v:<node_id>" → ""
    store_->Put(NodeKey(node_id), "", NextTimestamp());
}

void GraphDB::AddEdge(const std::string& from_node,
                       const std::string& to_node)
{
    ValidateNodeId(from_node);
    ValidateNodeId(to_node);

    // Implicitly create both endpoints if not already present.
    // We use a dedicated timestamp for each Put so MVCC history is preserved.
    const uint64_t ts_from = NextTimestamp();
    store_->Put(NodeKey(from_node), "", ts_from);

    const uint64_t ts_to = NextTimestamp();
    store_->Put(NodeKey(to_node), "", ts_to);

    // Write: "e:<from>:<to>" → ""
    store_->Put(EdgeKey(from_node, to_node), "", NextTimestamp());
}

void GraphDB::RemoveNode(const std::string& node_id) {
    ValidateNodeId(node_id);

    // 1. Tombstone the node key.
    store_->Delete(NodeKey(node_id), NextTimestamp());

    // 2. Tombstone all outgoing edges from this node.
    //    We scan at READ_LATEST to find every live outgoing edge.
    const std::string prefix = EdgeScanPrefix(node_id);
    auto outgoing = store_->Scan(prefix, READ_LATEST);
    for (const auto& [edge_key, _] : outgoing) {
        store_->Delete(edge_key, NextTimestamp());
    }

    // NOTE: Incoming edges (e:<other>:<node_id>) are NOT deleted here.
    // Those will be implicitly filtered out during SCC traversal because
    // NodeExists(node_id) returns false, and GetAllNodes() won't include it.
    // Full bidirectional cleanup is deferred to Phase 3.
}

void GraphDB::RemoveEdge(const std::string& from_node,
                          const std::string& to_node)
{
    ValidateNodeId(from_node);
    ValidateNodeId(to_node);
    store_->Delete(EdgeKey(from_node, to_node), NextTimestamp());
}

// ============================================================================
// Graph query operations
// ============================================================================

std::vector<std::string> GraphDB::GetAllNodes() const {
    // Scan all keys with prefix "v:" to enumerate live nodes.
    auto pairs = store_->Scan(NODE_PREFIX, READ_LATEST);
    std::vector<std::string> nodes;
    nodes.reserve(pairs.size());
    for (const auto& [key, _] : pairs) {
        nodes.push_back(ParseNodeKey(key));
    }
    // Scan results are in lexicographic key order, so node list is already
    // sorted — no additional sorting required.
    return nodes;
}

std::vector<std::string> GraphDB::GetNeighbors(const std::string& node_id) const {
    // Scan all keys with prefix "e:<node_id>:" to find outgoing edges.
    const std::string prefix = EdgeScanPrefix(node_id);
    auto pairs = store_->Scan(prefix, READ_LATEST);
    std::vector<std::string> neighbors;
    neighbors.reserve(pairs.size());
    for (const auto& [key, _] : pairs) {
        // Filter: only include neighbours that are still live nodes.
        // This handles the case where a target node was deleted but its
        // incoming edge was not cleaned up (see RemoveNode() note).
        const std::string dest = ParseEdgeDest(key, node_id);
        if (NodeExists(dest)) {
            neighbors.push_back(dest);
        }
    }
    return neighbors;
}

bool GraphDB::NodeExists(const std::string& node_id) const {
    return store_->Get(NodeKey(node_id), READ_LATEST).has_value();
}

bool GraphDB::EdgeExists(const std::string& from_node,
                          const std::string& to_node) const
{
    return store_->Get(EdgeKey(from_node, to_node), READ_LATEST).has_value();
}

// ============================================================================
// Storage control
// ============================================================================

void GraphDB::Flush() {
    store_->Flush();
}

// ============================================================================
// Tarjan's Strongly Connected Components — Iterative Implementation
//
// Algorithm overview (recursive pseudocode for reference):
//
//   tarjan(u):
//     disc[u] = low[u] = timer++
//     push u onto scc_stack; mark on_stack[u] = true
//     for each v in neighbors(u):
//       if v not yet visited:
//         tarjan(v)               // "tree edge"
//         low[u] = min(low[u], low[v])
//       else if on_stack[v]:
//         low[u] = min(low[u], disc[v])  // "back/cross edge"
//     if low[u] == disc[u]:       // u is the root of an SCC
//       pop all nodes down to and including u from scc_stack → new SCC
//
// Iterative adaptation:
//   Each "recursive call" to tarjan(v) is replaced by pushing a TarjanFrame
//   onto an explicit std::stack<TarjanFrame>.  The "return from recursion"
//   step is handled when a frame exhausts its neighbor list: we pop the
//   frame, propagate low[] to the parent frame, then check if we have an
//   SCC root.
//
// Dangling reference safety:
//   std::stack<TarjanFrame> uses std::deque internally.  Pushing to the back
//   of a deque does NOT invalidate references to existing elements.  However,
//   to avoid any subtle lifetime issues, we copy the current frame's node
//   string into a local variable BEFORE calling dfs_stack.pop().
//
// Complexity: O(V + E) — each node and each edge is visited exactly once.
// ============================================================================

SCCList GraphDB::ComputeSCC() const {
    // Fetch the full node list once.  GetAllNodes() returns nodes in
    // lexicographic order, which gives deterministic SCC output.
    const std::vector<std::string> all_nodes = GetAllNodes();

    // Tarjan's algorithm state — all heap-allocated via STL containers.
    std::unordered_map<std::string, int>  disc;      // discovery time
    std::unordered_map<std::string, int>  low;       // lowest disc reachable
    std::unordered_map<std::string, bool> on_stack;  // true iff node is on scc_stack
    std::stack<std::string>               scc_stack; // auxiliary SCC stack

    int     timer = 0;
    SCCList result;

    // Outer loop: ensures every node is visited even in a disconnected graph.
    for (const std::string& start : all_nodes) {
        if (disc.count(start)) {
            continue;  // already fully processed in a prior DFS tree
        }

        // -----------------------------------------------------------------
        // Initialise DFS from 'start'.
        // -----------------------------------------------------------------
        disc[start]     = low[start] = timer++;
        on_stack[start] = true;
        scc_stack.push(start);

        // Push the initial frame for 'start'.
        std::stack<TarjanFrame> dfs_stack;
        dfs_stack.push(TarjanFrame{start, GetNeighbors(start), 0});

        // -----------------------------------------------------------------
        // Iterative DFS
        // -----------------------------------------------------------------
        while (!dfs_stack.empty()) {
            TarjanFrame& frame = dfs_stack.top();

            if (frame.neighbor_idx < frame.neighbors.size()) {
                // There is still at least one unprocessed neighbour.
                const std::string& v = frame.neighbors[frame.neighbor_idx];
                ++frame.neighbor_idx;  // advance BEFORE any possible push

                if (!disc.count(v)) {
                    // -------------------------------------------------
                    // Tree edge: v has not been discovered yet.
                    // Initialise v's Tarjan state and push its frame.
                    // -------------------------------------------------
                    disc[v]     = low[v] = timer++;
                    on_stack[v] = true;
                    scc_stack.push(v);
                    dfs_stack.push(TarjanFrame{v, GetNeighbors(v), 0});
                    // NOTE: 'frame' (reference to old top) is still valid
                    // after push on std::deque — but we do NOT use 'frame'
                    // after this point in this branch.  The while loop will
                    // call dfs_stack.top() fresh on the next iteration.
                } else {
                    // -------------------------------------------------
                    // v has already been discovered.
                    // If it is still on the SCC stack it is a back/cross
                    // edge within the current SCC tree — update low[u].
                    // -------------------------------------------------
                    const auto it = on_stack.find(v);
                    if (it != on_stack.end() && it->second) {
                        // Use disc[v] (not low[v]) — Tarjan's rule.
                        const std::string& u = frame.node;
                        low[u] = std::min(low[u], disc[v]);
                    }
                    // If v is not on the SCC stack it belongs to an already
                    // finalised SCC — we do nothing (no low[] propagation).
                }
            } else {
                // ---------------------------------------------------------
                // All neighbours of this node have been processed.
                // "Return from recursion": pop the frame, propagate low[],
                // and check whether this node is the root of an SCC.
                // ---------------------------------------------------------

                // Copy node name BEFORE popping (avoids dangling reference).
                const std::string u = frame.node;
                dfs_stack.pop();

                // Propagate low[u] up to the parent frame (if one exists).
                if (!dfs_stack.empty()) {
                    const std::string& parent = dfs_stack.top().node;
                    low[parent] = std::min(low[parent], low[u]);
                }

                // Is u the root of a strongly connected component?
                if (low[u] == disc[u]) {
                    SCC scc;
                    // Pop every node from the auxiliary SCC stack down to
                    // and including u — they all belong to this SCC.
                    while (true) {
                        const std::string w = scc_stack.top();
                        scc_stack.pop();
                        on_stack[w] = false;
                        scc.push_back(w);
                        if (w == u) break;
                    }
                    result.push_back(std::move(scc));
                }
            }
        } // while (!dfs_stack.empty())
    } // for each start node

    return result;
}
