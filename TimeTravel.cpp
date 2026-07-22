// TimeTravel.cpp
#include "TimeTravel.h"
#include<functional>
#include <stack>
#include <algorithm>
#include <queue>
#include <set>

namespace graphlsm {

TemporalGraphView::TemporalGraphView(const IGraphDB& db, Timestamp target_ts)
    : db_(db), ts_(target_ts) {}

bool TemporalGraphView::NodeExistsAt(NodeId node) const {
    return db_.NodeExistsAt(node, ts_);
}

bool TemporalGraphView::EdgeExistsAt(NodeId from, NodeId to) const {
    // Edge exists only if both the edge MVCC entry exists and the target node exists
    if (!db_.EdgeExistsAt(from, to, ts_)) return false;
    if (!db_.NodeExistsAt(to, ts_)) return false;
    if (!db_.NodeExistsAt(from, ts_)) return false;
    return true;
}

std::vector<NodeId> TemporalGraphView::GetNeighborsAt(NodeId node) const {
    std::vector<NodeId> out;
    if (!NodeExistsAt(node)) return out;

    // Iterate all edges known to DB and filter those from 'node' that exist at ts_
    auto all_edges = db_.ListAllEdges();
    for (const auto& e : all_edges) {
        if (e.first != node) continue;
        if (EdgeExistsAt(e.first, e.second)) {
            out.push_back(e.second);
        }
    }
    // Deduplicate (ListAllEdges might contain duplicates in some implementations)
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void TemporalGraphView::buildAdjacency(std::unordered_map<NodeId, std::vector<NodeId>>& out_adj,
                                       std::unordered_set<NodeId>& out_nodes) const {
    out_adj.clear();
    out_nodes.clear();

    // Collect nodes present at ts_
    auto all_nodes = db_.ListAllNodeIDs();
    for (auto n : all_nodes) {
        if (db_.NodeExistsAt(n, ts_)) {
            out_nodes.insert(n);
            out_adj.emplace(n, std::vector<NodeId>{});
        }
    }

    // Collect edges present at ts_ where both endpoints exist
    auto all_edges = db_.ListAllEdges();
    for (const auto& e : all_edges) {
        NodeId u = e.first;
        NodeId v = e.second;
        if (out_nodes.find(u) == out_nodes.end()) continue;
        if (out_nodes.find(v) == out_nodes.end()) continue;
        if (db_.EdgeExistsAt(u, v, ts_)) {
            out_adj[u].push_back(v);
        }
    }
}

// Tarjan's SCC implementation
std::vector<std::vector<NodeId>> TemporalGraphView::FindCyclesAt() const {
    std::unordered_map<NodeId, std::vector<NodeId>> adj;
    std::unordered_set<NodeId> nodes;
    buildAdjacency(adj, nodes);

    std::unordered_map<NodeId, int> index_map;
    std::unordered_map<NodeId, int> lowlink;
    std::vector<NodeId> stack;
    std::unordered_set<NodeId> onstack;
    int index = 0;
    std::vector<std::vector<NodeId>> sccs;

    std::function<void(NodeId)> strongconnect = [&](NodeId v) {
        index_map[v] = index;
        lowlink[v] = index;
        index++;
        stack.push_back(v);
        onstack.insert(v);

        auto it = adj.find(v);
        if (it != adj.end()) {
            for (NodeId w : it->second) {
                if (index_map.find(w) == index_map.end()) {
                    strongconnect(w);
                    lowlink[v] = std::min(lowlink[v], lowlink[w]);
                } else if (onstack.count(w)) {
                    lowlink[v] = std::min(lowlink[v], index_map[w]);
                }
            }
        }

        if (lowlink[v] == index_map[v]) {
            std::vector<NodeId> component;
            while (true) {
                NodeId w = stack.back();
                stack.pop_back();
                onstack.erase(w);
                component.push_back(w);
                if (w == v) break;
            }
            // Consider component a cycle if size > 1 or a self-loop exists
            if (component.size() > 1) {
                sccs.push_back(component);
            } else {
                // check self-loop
                NodeId single = component.front();
                auto it2 = adj.find(single);
                if (it2 != adj.end()) {
                    for (NodeId nb : it2->second) {
                        if (nb == single) {
                            sccs.push_back(component);
                            break;
                        }
                    }
                }
            }
        }
    };

    for (NodeId v : nodes) {
        if (index_map.find(v) == index_map.end()) {
            strongconnect(v);
        }
    }

    return sccs;
}

TemporalGraphView::GraphDiff TemporalGraphView::GetGraphDiff(const IGraphDB& db, Timestamp ts1, Timestamp ts2) {
    GraphDiff diff;
    if (ts2 <= ts1) return diff;

    // Build node sets
    std::unordered_set<NodeId> nodes1, nodes2;
    for (auto n : db.ListAllNodeIDs()) {
        if (db.NodeExistsAt(n, ts1)) nodes1.insert(n);
        if (db.NodeExistsAt(n, ts2)) nodes2.insert(n);
    }

    // Nodes added: in nodes2 not in nodes1
    for (auto n : nodes2) {
        if (nodes1.find(n) == nodes1.end()) diff.added_nodes.push_back(n);
    }
    // Nodes removed: in nodes1 not in nodes2
    for (auto n : nodes1) {
        if (nodes2.find(n) == nodes2.end()) diff.removed_nodes.push_back(n);
    }

    // Build edge sets
    std::set<Edge> edges1, edges2;
    for (auto e : db.ListAllEdges()) {
        if (db.EdgeExistsAt(e.first, e.second, ts1)) {
            // ensure endpoints existed at ts1
            if (db.NodeExistsAt(e.first, ts1) && db.NodeExistsAt(e.second, ts1)) {
                edges1.insert(e);
            }
        }
        if (db.EdgeExistsAt(e.first, e.second, ts2)) {
            if (db.NodeExistsAt(e.first, ts2) && db.NodeExistsAt(e.second, ts2)) {
                edges2.insert(e);
            }
        }
    }

    for (const auto& e : edges2) {
        if (edges1.find(e) == edges1.end()) diff.added_edges.push_back(e);
    }
    for (const auto& e : edges1) {
        if (edges2.find(e) == edges2.end()) diff.removed_edges.push_back(e);
    }

    return diff;
}

} // namespace graphlsm
