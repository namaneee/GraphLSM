// test_timetravel.cpp
#include "TimeTravel.h"

#include <iostream>
#include <map>
#include <vector>
#include <algorithm>
#include <cassert>

using namespace graphlsm;

// Simple PASS/FAIL harness
#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            return 1; \
        } \
    } while (0)

#define TEST_PASS(msg) \
    do { std::cout << "PASS: " << msg << "\n"; } while (0)

// Mock in-memory GraphDB implementing MVCC semantics for tests.
// This is a lightweight stand-in for the real Phase-2 GraphDB.
class MockGraphDB : public IGraphDB {
public:
    // Mutations
    void CreateNode(NodeId id, Timestamp ts) {
        nodes_[id].push_back({ts, true});
    }
    void DeleteNode(NodeId id, Timestamp ts) {
        nodes_[id].push_back({ts, false});
    }
    void CreateEdge(NodeId from, NodeId to, Timestamp ts) {
        edges_[{from,to}].push_back({ts, true});
    }
    void DeleteEdge(NodeId from, NodeId to, Timestamp ts) {
        edges_[{from,to}].push_back({ts, false});
    }

    // IGraphDB interface
    std::vector<NodeId> ListAllNodeIDs() const override {
        std::vector<NodeId> out;
        out.reserve(nodes_.size());
        for (const auto& kv : nodes_) out.push_back(kv.first);
        return out;
    }

    std::vector<Edge> ListAllEdges() const override {
        std::vector<Edge> out;
        out.reserve(edges_.size());
        for (const auto& kv : edges_) out.push_back(kv.first);
        return out;
    }

    bool NodeExistsAt(NodeId node, Timestamp target_ts) const override {
        auto it = nodes_.find(node);
        if (it == nodes_.end()) return false;
        const auto& vec = it->second;
        // find largest ts <= target_ts
        Timestamp best_ts = 0;
        bool found = false;
        bool val = false;
        for (const auto& p : vec) {
            if (p.first <= target_ts) {
                if (!found || p.first > best_ts) {
                    best_ts = p.first;
                    val = p.second;
                    found = true;
                }
            }
        }
        if (!found) return false;
        return val;
    }

    bool EdgeExistsAt(NodeId from, NodeId to, Timestamp target_ts) const override {
        auto it = edges_.find({from,to});
        if (it == edges_.end()) return false;
        const auto& vec = it->second;
        Timestamp best_ts = 0;
        bool found = false;
        bool val = false;
        for (const auto& p : vec) {
            if (p.first <= target_ts) {
                if (!found || p.first > best_ts) {
                    best_ts = p.first;
                    val = p.second;
                    found = true;
                }
            }
        }
        if (!found) return false;
        return val;
    }

private:
    // For each node id: list of (ts, present)
    std::map<NodeId, std::vector<std::pair<Timestamp,bool>>> nodes_;
    // For each edge: list of (ts, present)
    std::map<Edge, std::vector<std::pair<Timestamp,bool>>> edges_;
};

// Helper to check vector contents ignoring order
template<typename T>
bool vec_equal_unordered(std::vector<T> a, std::vector<T> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

int run_tests() {
    MockGraphDB db;

    // Epoch 1: t = 100 create nodes and edges forming a 3-cycle 1->2->3->1
    db.CreateNode(1, 100);
    db.CreateNode(2, 100);
    db.CreateNode(3, 100);

    db.CreateEdge(1,2,100);
    db.CreateEdge(2,3,100);
    db.CreateEdge(3,1,100);

    // Epoch 2: t = 200 delete node 3 and edge 2->3 (simulate removal)
    db.DeleteEdge(2,3,200);
    db.DeleteNode(3,200);
    // Also delete edge 3->1 at 200 (since node 3 removed, but we explicitly tombstone)
    db.DeleteEdge(3,1,200);

    // Epoch 3: t = 300 recreate node 3 and edge 2->3 but not 3->1 (break cycle)
    db.CreateNode(3,300);
    db.CreateEdge(2,3,300);
    // create a self-loop on node 2 at t=300 to test self-loop detection
    db.CreateEdge(2,2,300);

    // Additional: at t=400 create node 4 and edge 3->4
    db.CreateNode(4,400);
    db.CreateEdge(3,4,400);

    // Snapshot at t=100 should have nodes 1,2,3 and edges forming 3-cycle
    {
        TemporalGraphView view(db, 100);
        TEST_ASSERT(view.NodeExistsAt(1), "Node 1 exists at t=100");
        TEST_ASSERT(view.NodeExistsAt(2), "Node 2 exists at t=100");
        TEST_ASSERT(view.NodeExistsAt(3), "Node 3 exists at t=100");

        TEST_ASSERT(view.EdgeExistsAt(1,2), "Edge 1->2 exists at t=100");
        TEST_ASSERT(view.EdgeExistsAt(2,3), "Edge 2->3 exists at t=100");
        TEST_ASSERT(view.EdgeExistsAt(3,1), "Edge 3->1 exists at t=100");

        auto neigh1 = view.GetNeighborsAt(1);
        TEST_ASSERT(vec_equal_unordered(neigh1, std::vector<NodeId>{2}), "Neighbors of 1 at t=100 == {2}");

        auto cycles = view.FindCyclesAt();
        // Expect one cycle containing 1,2,3 (order may vary)
        bool found_cycle = false;
        for (const auto& comp : cycles) {
            if (comp.size() == 3) {
                std::vector<NodeId> sorted = comp;
                std::sort(sorted.begin(), sorted.end());
                if (sorted == std::vector<NodeId>{1,2,3}) found_cycle = true;
            }
        }
        TEST_ASSERT(found_cycle, "Tarjan found 3-cycle at t=100");

        TEST_PASS("Snapshot t=100 checks");
    }

    // Snapshot at t=200: node 3 deleted, edges involving 3 removed
    {
        TemporalGraphView view(db, 200);
        TEST_ASSERT(view.NodeExistsAt(1), "Node 1 exists at t=200");
        TEST_ASSERT(view.NodeExistsAt(2), "Node 2 exists at t=200");
        TEST_ASSERT(!view.NodeExistsAt(3), "Node 3 does NOT exist at t=200");

        TEST_ASSERT(view.EdgeExistsAt(1,2), "Edge 1->2 exists at t=200");
        TEST_ASSERT(!view.EdgeExistsAt(2,3), "Edge 2->3 does NOT exist at t=200");
        TEST_ASSERT(!view.EdgeExistsAt(3,1), "Edge 3->1 does NOT exist at t=200");

        auto cycles = view.FindCyclesAt();
        // No cycles expected (only 1->2, no back edges)
        TEST_ASSERT(cycles.empty(), "No cycles at t=200");

        TEST_PASS("Snapshot t=200 checks");
    }

    // Snapshot at t=300: node 3 recreated, edges 1->2 and 2->3 exist, but 3->1 absent -> no 3-cycle.
    // Also self-loop 2->2 exists, which should be reported as a cycle (self-loop).
    {
        TemporalGraphView view(db, 300);
        TEST_ASSERT(view.NodeExistsAt(3), "Node 3 exists at t=300");
        TEST_ASSERT(view.EdgeExistsAt(2,3), "Edge 2->3 exists at t=300");
        TEST_ASSERT(!view.EdgeExistsAt(3,1), "Edge 3->1 does NOT exist at t=300");

        auto cycles = view.FindCyclesAt();
        // Expect at least one cycle: self-loop on 2
        bool found_selfloop = false;
        for (const auto& comp : cycles) {
            if (comp.size() == 1 && comp.front() == 2) found_selfloop = true;
        }
        TEST_ASSERT(found_selfloop, "Self-loop on 2 detected at t=300");

        // Ensure 3-cycle not present
        bool found_3cycle = false;
        for (const auto& comp : cycles) {
            if (comp.size() == 3) found_3cycle = true;
        }
        TEST_ASSERT(!found_3cycle, "3-cycle not present at t=300");

        TEST_PASS("Snapshot t=300 checks");
    }

    // Graph diffs
    {
        // diff from 100 -> 200: node 3 removed, edges 2->3 and 3->1 removed
        auto diff_100_200 = TemporalGraphView::GetGraphDiff(db, 100, 200);
        TEST_ASSERT(vec_equal_unordered(diff_100_200.removed_nodes, std::vector<NodeId>{3}), "Node 3 removed between 100 and 200");
        // removed edges should include 2->3 and 3->1 (order not important)
        std::vector<Edge> expected_removed_edges = {{2,3},{3,1}};
        TEST_ASSERT(vec_equal_unordered(diff_100_200.removed_edges, expected_removed_edges), "Edges 2->3 and 3->1 removed between 100 and 200");

        // diff from 200 -> 300: node 3 added back, edge 2->3 added, self-loop 2->2 added
        auto diff_200_300 = TemporalGraphView::GetGraphDiff(db, 200, 300);
        TEST_ASSERT(vec_equal_unordered(diff_200_300.added_nodes, std::vector<NodeId>{3}), "Node 3 added between 200 and 300");
        // added edges should include 2->3 and 2->2
        std::vector<Edge> expected_added_edges = {{2,3},{2,2}};
        TEST_ASSERT(vec_equal_unordered(diff_200_300.added_edges, expected_added_edges), "Edges 2->3 and 2->2 added between 200 and 300");

        // diff from 100 -> 300: node 3 present in both, but edges changed: 3->1 removed, 2->2 added
        auto diff_100_300 = TemporalGraphView::GetGraphDiff(db, 100, 300);
        // removed edges should include 3->1
        TEST_ASSERT(vec_equal_unordered(diff_100_300.removed_edges, std::vector<Edge>{{3,1}}), "Edge 3->1 removed between 100 and 300");
        // added edges should include 2->2
        TEST_ASSERT(vec_equal_unordered(diff_100_300.added_edges, std::vector<Edge>{{2,2}}), "Edge 2->2 added between 100 and 300");

        TEST_PASS("Graph diff checks");
    }

    // Additional snapshot at t=400: node 4 and edge 3->4 exist
    {
        TemporalGraphView view(db, 400);
        TEST_ASSERT(view.NodeExistsAt(4), "Node 4 exists at t=400");
        TEST_ASSERT(view.EdgeExistsAt(3,4), "Edge 3->4 exists at t=400");

        // Ensure neighbors of 3 include 4 and maybe none else
        auto neigh3 = view.GetNeighborsAt(3);
        TEST_ASSERT(std::find(neigh3.begin(), neigh3.end(), 4) != neigh3.end(), "Neighbor 4 present for node 3 at t=400");

        TEST_PASS("Snapshot t=400 checks");
    }

    std::cout << "All tests passed.\n";
    return 0;
}

int main() {
    int res = run_tests();
    if (res == 0) {
        std::cout << "TEST_SUITE: PASS\n";
    } else {
        std::cout << "TEST_SUITE: FAIL\n";
    }
    return res;
}
