// ============================================================================
// test_graph.cpp — Phase 2: Graph Abstraction Layer Test Suite
// GraphLSM Project
//
// Build (MinGW / Windows PowerShell — from the GraphLSM directory):
//   g++ -std=c++17 -Wall -Wextra -O2 ^
//       -o test_graph.exe ^
//       test_graph.cpp GraphLayer.cpp
//   ./test_graph.exe
//
// Exit code: 0 all tests pass, 1 on any failure.
// ============================================================================

#include "GraphLayer.h"

#include <iostream>
#include <sstream>
#include <map>
#include <unordered_map>
#include <vector>
#include <string>
#include <optional>
#include <utility>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cassert>
#include <stdexcept>
#include <set>

// ============================================================================
// PASS / FAIL test infrastructure
// ============================================================================

static int g_total  = 0;
static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_TRUE(condition, name)                                              \
    do {                                                                          \
        ++g_total;                                                                \
        if (condition) {                                                          \
            ++g_passed;                                                           \
            std::cout << "  [PASS] " << (name) << "\n";                          \
        } else {                                                                  \
            ++g_failed;                                                           \
            std::cout << "  [FAIL] " << (name)                                   \
                      << "  (line " << __LINE__ << ")\n";                         \
        }                                                                         \
    } while (false)

#define ASSERT_EQ(actual, expected, name)                                         \
    do {                                                                          \
        ++g_total;                                                                \
        if ((actual) == (expected)) {                                             \
            ++g_passed;                                                           \
            std::cout << "  [PASS] " << (name) << "\n";                          \
        } else {                                                                  \
            ++g_failed;                                                           \
            std::ostringstream _ss;                                               \
            _ss << "  [FAIL] " << (name)                                         \
                << "  expected=" << (expected)                                    \
                << "  actual=" << (actual)                                        \
                << "  (line " << __LINE__ << ")";                                 \
            std::cout << _ss.str() << "\n";                                       \
        }                                                                         \
    } while (false)

#define ASSERT_FALSE(condition, name) ASSERT_TRUE(!(condition), name)

// ============================================================================
// InMemoryKVStore — fully MVCC-correct IKeyValueStore for testing.
//
// Stores per-key version histories as:
//   key → std::map<timestamp, VersionEntry>
// where VersionEntry.is_tombstone determines deletion.
//
// Get(key, read_ts): return the value of the latest version with
//   write_ts <= read_ts, or nullopt if that version is a tombstone.
//
// Scan(prefix, read_ts): for each key starting with prefix, apply the same
//   Get logic and return live key-value pairs in sorted key order.
//
// Flush(): no-op (data already in memory).  Sets a flush_count for testing.
// ============================================================================

class InMemoryKVStore : public IKeyValueStore {
public:
    InMemoryKVStore() : flush_count_(0) {}

    void Put(const std::string& key,
             const std::string& value,
             uint64_t           write_timestamp) override
    {
        versions_[key][write_timestamp] = VersionEntry{value, /*is_tombstone=*/false};
    }

    void Delete(const std::string& key, uint64_t write_timestamp) override {
        versions_[key][write_timestamp] = VersionEntry{"", /*is_tombstone=*/true};
    }

    std::optional<std::string> Get(const std::string& key,
                                   uint64_t read_timestamp) const override
    {
        auto kit = versions_.find(key);
        if (kit == versions_.end()) return std::nullopt;

        // Find the latest version with write_ts <= read_timestamp.
        const auto& ts_map = kit->second;
        auto it = ts_map.upper_bound(read_timestamp);
        if (it == ts_map.begin()) return std::nullopt;  // all versions too new
        --it;  // largest ts <= read_timestamp

        if (it->second.is_tombstone) return std::nullopt;
        return it->second.value;
    }

    std::vector<std::pair<std::string, std::string>>
    Scan(const std::string& prefix, uint64_t read_timestamp) const override
    {
        std::vector<std::pair<std::string, std::string>> result;

        // std::map is sorted, so iterating gives lexicographic order.
        for (const auto& [key, ts_map] : versions_) {
            // Check prefix match.
            if (key.size() < prefix.size()) continue;
            if (key.substr(0, prefix.size()) != prefix) {
                // Since the map is sorted, once the key no longer starts with
                // the prefix and is lexicographically greater, we can break.
                if (key > prefix) {
                    // Check if key could still match: only break if there's
                    // definitely no more matching key.
                    // A key matches prefix iff it starts with prefix.
                    // Since the map is sorted, if key > prefix + '\xff'... 
                    // actually a simple check: the key starts with prefix only
                    // if key[0..prefix.size()-1] == prefix.  If key is
                    // lexicographically after the last possible key matching
                    // prefix (i.e., prefix with last char incremented), break.
                    // For simplicity, just continue scanning.
                    continue;
                }
                continue;
            }

            // Get the visible value at read_timestamp.
            auto it = ts_map.upper_bound(read_timestamp);
            if (it == ts_map.begin()) continue;
            --it;
            if (it->second.is_tombstone) continue;

            result.emplace_back(key, it->second.value);
        }
        return result;
    }

    void Flush() override {
        ++flush_count_;
    }

    int flush_count() const { return flush_count_; }

    // Total number of keys (including tombstoned ones) — for internal inspection.
    size_t total_key_count() const { return versions_.size(); }

private:
    struct VersionEntry {
        std::string value;
        bool        is_tombstone;
    };

    // Outer map: key → version history.
    // Inner map: write_timestamp → VersionEntry (sorted ascending by ts).
    std::map<std::string, std::map<uint64_t, VersionEntry>> versions_;
    int flush_count_;
};

// ============================================================================
// Test helpers
// ============================================================================

// Sort an SCC's node list alphabetically (for deterministic comparison).
static SCC SortedSCC(SCC scc) {
    std::sort(scc.begin(), scc.end());
    return scc;
}

// Sort the SCCList by each SCC's sorted first element, then return.
// This gives a canonical form for comparing SCC sets regardless of order.
static SCCList CanonicalSCCList(SCCList list) {
    for (auto& scc : list) {
        std::sort(scc.begin(), scc.end());
    }
    std::sort(list.begin(), list.end(), [](const SCC& a, const SCC& b) {
        if (a.empty() && b.empty()) return false;
        if (a.empty()) return true;
        if (b.empty()) return false;
        return a[0] < b[0];
    });
    return list;
}

// Predicate: does 'sccs' contain an SCC equal to 'expected_scc'?
// Both the SCCList and the expected_scc are sorted before comparison.
static bool SCCListContains(const SCCList& sccs, SCC expected_scc) {
    std::sort(expected_scc.begin(), expected_scc.end());
    for (const auto& scc : sccs) {
        SCC sorted = scc;
        std::sort(sorted.begin(), sorted.end());
        if (sorted == expected_scc) return true;
    }
    return false;
}

// Return a sorted, printable representation of an SCC for error messages.
static std::string FormatSCC(SCC scc) {
    std::sort(scc.begin(), scc.end());
    std::ostringstream oss;
    oss << "{";
    for (size_t i = 0; i < scc.size(); ++i) {
        if (i) oss << ", ";
        oss << scc[i];
    }
    oss << "}";
    return oss.str();
}

// ============================================================================
// Suite 1: Key Encoding
// ============================================================================
static void TestKeyEncoding() {
    std::cout << "=== Suite 1: Key Encoding ===\n";

    ASSERT_EQ(GraphDB::NodeKey("alice"),       std::string("v:alice"),
              "K1: NodeKey encodes correctly");
    ASSERT_EQ(GraphDB::NodeKey("x"),           std::string("v:x"),
              "K2: NodeKey single-char node");
    ASSERT_EQ(GraphDB::EdgeKey("a", "b"),      std::string("e:a:b"),
              "K3: EdgeKey encodes 'a→b'");
    ASSERT_EQ(GraphDB::EdgeKey("foo", "bar"),  std::string("e:foo:bar"),
              "K4: EdgeKey encodes 'foo→bar'");
    ASSERT_EQ(GraphDB::EdgeScanPrefix("alice"), std::string("e:alice:"),
              "K5: EdgeScanPrefix correct");

    ASSERT_EQ(GraphDB::ParseNodeKey("v:alice"), std::string("alice"),
              "K6: ParseNodeKey round-trips");
    ASSERT_EQ(GraphDB::ParseEdgeDest("e:foo:bar", "foo"), std::string("bar"),
              "K7: ParseEdgeDest round-trips");

    // Invalid inputs — should throw
    bool threw = false;
    try { GraphDB::ParseNodeKey("e:wrong"); } catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw, "K8: ParseNodeKey throws on non-v: key");

    threw = false;
    try { GraphDB::ParseEdgeDest("e:wrong:dst", "other"); }
    catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw, "K9: ParseEdgeDest throws on prefix mismatch");

    std::cout << "\n";
}

// ============================================================================
// Suite 2: Node and Edge Mutations
// ============================================================================
static void TestMutations() {
    std::cout << "=== Suite 2: Node and Edge Mutations ===\n";

    InMemoryKVStore store;
    GraphDB db(&store);

    // --- AddNode ---
    db.AddNode("A");
    db.AddNode("B");
    ASSERT_TRUE(db.NodeExists("A"),  "M1: NodeExists after AddNode");
    ASSERT_TRUE(db.NodeExists("B"),  "M2: second node exists");
    ASSERT_FALSE(db.NodeExists("Z"), "M3: phantom node does not exist");

    // --- AddEdge (also implicitly creates nodes) ---
    db.AddEdge("A", "C");   // C is auto-created
    ASSERT_TRUE(db.NodeExists("C"),         "M4: AddEdge auto-creates 'C'");
    ASSERT_TRUE(db.EdgeExists("A", "C"),    "M5: EdgeExists after AddEdge");
    ASSERT_FALSE(db.EdgeExists("C", "A"),   "M6: reverse edge does not exist");

    // --- GetAllNodes ---
    auto nodes = db.GetAllNodes();
    ASSERT_EQ(nodes.size(), static_cast<size_t>(3), "M7: GetAllNodes returns 3 nodes");
    // Nodes are in sorted order ("A", "B", "C")
    ASSERT_EQ(nodes[0], std::string("A"), "M8: first node is 'A'");
    ASSERT_EQ(nodes[1], std::string("B"), "M9: second node is 'B'");
    ASSERT_EQ(nodes[2], std::string("C"), "M10: third node is 'C'");

    // --- GetNeighbors ---
    db.AddEdge("A", "B");
    auto nbrs = db.GetNeighbors("A");
    std::sort(nbrs.begin(), nbrs.end());
    ASSERT_EQ(nbrs.size(), static_cast<size_t>(2), "M11: A has 2 neighbours");
    ASSERT_EQ(nbrs[0], std::string("B"), "M12: A→B exists");
    ASSERT_EQ(nbrs[1], std::string("C"), "M13: A→C exists");

    // --- RemoveEdge ---
    db.RemoveEdge("A", "B");
    ASSERT_FALSE(db.EdgeExists("A", "B"), "M14: A→B removed");
    ASSERT_TRUE(db.EdgeExists("A", "C"),  "M15: A→C still exists after removing A→B");

    // --- RemoveNode ---
    db.RemoveNode("A");
    ASSERT_FALSE(db.NodeExists("A"), "M16: 'A' removed");
    // A→C edge should also be removed
    ASSERT_FALSE(db.EdgeExists("A", "C"),
                 "M17: A→C edge removed when A is deleted");

    // --- AddNode with invalid ID (contains ':') ---
    bool threw = false;
    try { db.AddNode("bad:id"); }
    catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw, "M18: AddNode rejects node ID containing ':'");

    // --- AddEdge with invalid ID ---
    threw = false;
    try { db.AddEdge("ok", "bad:id"); }
    catch (const std::invalid_argument&) { threw = true; }
    ASSERT_TRUE(threw, "M19: AddEdge rejects to_node ID containing ':'");

    // --- Idempotent AddNode ---
    db.AddNode("D");
    db.AddNode("D");  // second call — no duplicate node
    nodes = db.GetAllNodes();
    size_t d_count = 0;
    for (const auto& n : nodes) if (n == "D") ++d_count;
    ASSERT_EQ(d_count, static_cast<size_t>(1), "M20: AddNode is idempotent");

    // --- Flush increments flush_count ---
    int before = store.flush_count();
    db.Flush();
    ASSERT_EQ(store.flush_count(), before + 1, "M21: Flush() delegates to store");

    std::cout << "\n";
}

// ============================================================================
// Suite 3: Tarjan's SCC — Primary Scenario
//
// Graph structure (deliberately chosen for multiple overlapping cycles):
//
//   Node set: {A, B, C, D, E, F, G}
//
//   Edges:
//     A → B          |  B → C          |  C → A        (3-cycle: SCC1)
//     D → E          |  E → D                           (2-cycle: SCC2)
//     F → A                                             (F → SCC1; F is singleton)
//     G → D                                             (G → SCC2; G is singleton)
//     B → D                                             (SCC1 → SCC2; cross-SCC edge)
//
//   Expected SCCs (any order, any internal order):
//     {A, B, C}   ← strong 3-cycle
//     {D, E}      ← strong 2-cycle
//     {F}         ← singleton (no incoming cycle)
//     {G}         ← singleton (no incoming cycle)
//
//   Condensation DAG:
//     F → {A,B,C} → {D,E}
//     G → {D,E}
// ============================================================================
static void TestSCCPrimaryScenario() {
    std::cout << "=== Suite 3: Tarjan SCC — Primary Scenario ===\n";

    InMemoryKVStore store;
    GraphDB db(&store);

    // Build the graph
    db.AddNode("A");  db.AddNode("B");  db.AddNode("C");
    db.AddNode("D");  db.AddNode("E");
    db.AddNode("F");  db.AddNode("G");

    // 3-cycle A→B→C→A
    db.AddEdge("A", "B");
    db.AddEdge("B", "C");
    db.AddEdge("C", "A");

    // 2-cycle D→E→D
    db.AddEdge("D", "E");
    db.AddEdge("E", "D");

    // Singletons pointing into cycles
    db.AddEdge("F", "A");
    db.AddEdge("G", "D");

    // Cross-SCC edge (SCC1 → SCC2 — does not create a new SCC)
    db.AddEdge("B", "D");

    // ------ FLUSH to storage ------
    // Simulates the "flush to LSM engine" step described in the requirements.
    // The InMemoryKVStore flush is a no-op, but this call verifies that
    // GraphDB::Flush() delegates correctly and that SCC still works after.
    db.Flush();

    // ------ Query SCC ------
    SCCList sccs = db.ComputeSCC();

    std::cout << "  [INFO] SCCs found: " << sccs.size() << "\n";
    for (const auto& scc : sccs) {
        std::cout << "    " << FormatSCC(scc) << "\n";
    }
    std::cout << "\n";

    // T1: Exactly 4 SCCs
    ASSERT_EQ(sccs.size(), static_cast<size_t>(4),
              "S1: exactly 4 SCCs detected");

    // T2: SCC {A, B, C} exists
    ASSERT_TRUE(SCCListContains(sccs, {"A", "B", "C"}),
                "S2: SCC {A,B,C} (3-cycle) detected");

    // T3: SCC {D, E} exists
    ASSERT_TRUE(SCCListContains(sccs, {"D", "E"}),
                "S3: SCC {D,E} (2-cycle) detected");

    // T4: F is a singleton SCC
    ASSERT_TRUE(SCCListContains(sccs, {"F"}),
                "S4: {F} is a singleton SCC");

    // T5: G is a singleton SCC
    ASSERT_TRUE(SCCListContains(sccs, {"G"}),
                "S5: {G} is a singleton SCC");

    // T6: B is NOT its own singleton (it is part of the 3-cycle)
    ASSERT_FALSE(SCCListContains(sccs, {"B"}),
                 "S6: {B} alone is not an SCC (B is in the 3-cycle)");

    // T7: D is NOT its own singleton
    ASSERT_FALSE(SCCListContains(sccs, {"D"}),
                 "S7: {D} alone is not an SCC (D is in the 2-cycle)");

    // T8: Cross-SCC edge (B→D) does not merge the two SCCs
    ASSERT_FALSE(SCCListContains(sccs, {"A", "B", "C", "D", "E"}),
                 "S8: cross-SCC edge B→D does not merge SCC1 and SCC2");

    // T9: Every node appears in exactly one SCC
    std::unordered_map<std::string, int> node_scc_count;
    for (const auto& scc : sccs) {
        for (const auto& n : scc) {
            ++node_scc_count[n];
        }
    }
    bool each_node_once = true;
    for (const auto& [n, cnt] : node_scc_count) {
        if (cnt != 1) { each_node_once = false; break; }
    }
    ASSERT_TRUE(each_node_once && node_scc_count.size() == 7,
                "S9: all 7 nodes appear in exactly one SCC");

    std::cout << "\n";
}

// ============================================================================
// Suite 4: Tarjan's SCC — Edge Cases
// ============================================================================
static void TestSCCEdgeCases() {
    std::cout << "=== Suite 4: Tarjan SCC — Edge Cases ===\n";

    // --- E1: Empty graph ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(0),
                  "E1: empty graph → 0 SCCs");
    }

    // --- E2: Single node, no edges ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        db.AddNode("solo");
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(1),
                  "E2a: single-node graph → 1 SCC");
        ASSERT_TRUE(SCCListContains(sccs, {"solo"}),
                    "E2b: the SCC is {solo}");
    }

    // --- E3: Self-loop (a node pointing to itself) ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        db.AddNode("X");
        db.AddEdge("X", "X");   // self-loop
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(1),
                  "E3a: self-loop → 1 SCC");
        ASSERT_TRUE(SCCListContains(sccs, {"X"}),
                    "E3b: self-loop SCC is {X}");
    }

    // --- E4: Linear chain (DAG — all singletons) ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        db.AddEdge("P", "Q");
        db.AddEdge("Q", "R");
        db.AddEdge("R", "S");
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(4),
                  "E4a: linear chain P→Q→R→S → 4 singleton SCCs");
        ASSERT_TRUE(SCCListContains(sccs, {"P"}), "E4b: {P} singleton");
        ASSERT_TRUE(SCCListContains(sccs, {"Q"}), "E4c: {Q} singleton");
        ASSERT_TRUE(SCCListContains(sccs, {"R"}), "E4d: {R} singleton");
        ASSERT_TRUE(SCCListContains(sccs, {"S"}), "E4e: {S} singleton");
    }

    // --- E5: Full cycle (all nodes form one SCC) ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        // 5-cycle: 1→2→3→4→5→1
        db.AddEdge("1", "2");
        db.AddEdge("2", "3");
        db.AddEdge("3", "4");
        db.AddEdge("4", "5");
        db.AddEdge("5", "1");
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(1),
                  "E5a: 5-cycle → 1 SCC");
        ASSERT_EQ(sccs[0].size(), static_cast<size_t>(5),
                  "E5b: single SCC has 5 members");
    }

    // --- E6: Two disjoint cycles, no connecting edges ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        db.AddEdge("a1", "a2");  db.AddEdge("a2", "a1");  // cycle 1
        db.AddEdge("b1", "b2");  db.AddEdge("b2", "b1");  // cycle 2
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(2),
                  "E6a: two disjoint 2-cycles → 2 SCCs");
        ASSERT_TRUE(SCCListContains(sccs, {"a1", "a2"}),
                    "E6b: SCC {a1,a2} found");
        ASSERT_TRUE(SCCListContains(sccs, {"b1", "b2"}),
                    "E6c: SCC {b1,b2} found");
    }

    // --- E7: Node deleted mid-graph should not appear in SCCs ---
    {
        InMemoryKVStore store;
        GraphDB db(&store);
        db.AddEdge("m", "n");
        db.AddEdge("n", "m");   // m↔n cycle
        db.AddEdge("n", "o");   // o is a singleton
        db.RemoveNode("o");     // delete o — should vanish from SCCs
        auto sccs = db.ComputeSCC();
        ASSERT_EQ(sccs.size(), static_cast<size_t>(1),
                  "E7a: after deleting 'o', only 1 SCC remains");
        ASSERT_TRUE(SCCListContains(sccs, {"m", "n"}),
                    "E7b: remaining SCC is {m,n}");
        bool o_in_sccs = false;
        for (const auto& scc : sccs)
            for (const auto& n : scc)
                if (n == "o") o_in_sccs = true;
        ASSERT_FALSE(o_in_sccs, "E7c: deleted node 'o' does not appear in any SCC");
    }

    std::cout << "\n";
}

// ============================================================================
// Suite 5: MVCC Temporal Isolation
//
// Verifies that the graph correctly reflects the MVCC timestamping from Phase 1:
// older versions of a key are superseded by newer writes, and tombstones hide
// previous values.
// ============================================================================
static void TestMVCC() {
    std::cout << "=== Suite 5: MVCC Temporal Isolation ===\n";

    InMemoryKVStore store;
    GraphDB db(&store);

    // Add a node, delete it, re-add it.
    db.AddNode("phoenix");               // write @ ts1
    db.RemoveNode("phoenix");            // tombstone @ ts2
    db.AddNode("phoenix");               // write @ ts3

    // Latest version should be alive.
    ASSERT_TRUE(db.NodeExists("phoenix"),
                "V1: node re-added after deletion is visible");

    // Add an edge, delete it, verify it's gone.
    db.AddEdge("src", "dst");
    ASSERT_TRUE(db.EdgeExists("src", "dst"),    "V2: edge exists after AddEdge");
    db.RemoveEdge("src", "dst");
    ASSERT_FALSE(db.EdgeExists("src", "dst"),   "V3: edge gone after RemoveEdge");

    // After removing the edge, re-add it — it should reappear.
    db.AddEdge("src", "dst");
    ASSERT_TRUE(db.EdgeExists("src", "dst"),    "V4: edge visible after re-add");

    // Verify GetNeighbors respects tombstones.
    db.RemoveEdge("src", "dst");
    auto nbrs = db.GetNeighbors("src");
    bool dst_in_nbrs = false;
    for (const auto& n : nbrs) if (n == "dst") dst_in_nbrs = true;
    ASSERT_FALSE(dst_in_nbrs,
                 "V5: deleted edge not returned by GetNeighbors");

    // SCC on a graph with a deleted node: re-create a cycle then delete one node.
    db.AddEdge("X", "Y");
    db.AddEdge("Y", "X");  // X↔Y cycle
    db.RemoveNode("Y");     // delete Y → cycle breaks → X is singleton
    auto sccs = db.ComputeSCC();

    // Find X's SCC
    bool x_singleton = false;
    for (const auto& scc : sccs) {
        if (scc.size() == 1 && scc[0] == "X") { x_singleton = true; break; }
    }
    ASSERT_TRUE(x_singleton,
                "V6: after deleting Y from X↔Y cycle, X is a singleton SCC");

    std::cout << "\n";
}

// ============================================================================
// Suite 6: InMemoryKVStore internal MVCC correctness
// ============================================================================
static void TestKVStoreInternals() {
    std::cout << "=== Suite 6: InMemoryKVStore MVCC Internals ===\n";

    InMemoryKVStore store;

    // Write two versions of the same key at different timestamps.
    store.Put("key", "v1", 100);
    store.Put("key", "v2", 200);

    // Reading at ts=150 → should see v1 (latest version with ts <= 150)
    auto v_at_150 = store.Get("key", 150);
    ASSERT_TRUE(v_at_150.has_value(), "I1: key visible at ts=150");
    ASSERT_EQ(v_at_150.value_or(""), std::string("v1"),
              "I2: ts=150 reads v1 (not yet v2)");

    // Reading at ts=200 → should see v2
    auto v_at_200 = store.Get("key", 200);
    ASSERT_TRUE(v_at_200.has_value(), "I3: key visible at ts=200");
    ASSERT_EQ(v_at_200.value_or(""), std::string("v2"),
              "I4: ts=200 reads v2");

    // Tombstone at ts=300 — reading at ts=300 → nullopt
    store.Delete("key", 300);
    auto v_at_300 = store.Get("key", 300);
    ASSERT_FALSE(v_at_300.has_value(), "I5: key tombstoned at ts=300 — invisible");

    // Reading at ts=299 → still sees v2
    auto v_at_299 = store.Get("key", 299);
    ASSERT_TRUE(v_at_299.has_value(), "I6: key visible at ts=299");
    ASSERT_EQ(v_at_299.value_or(""), std::string("v2"),
              "I7: ts=299 reads v2 (tombstone at 300 not yet applied)");

    // Reading before any write → nullopt
    auto v_at_0 = store.Get("key", 0);
    ASSERT_FALSE(v_at_0.has_value(), "I8: key invisible before first write (ts=0 < 100)");

    // Scan with prefix
    store.Put("v:alice", "",  10);
    store.Put("v:bob",   "",  20);
    store.Delete("v:bob",    30);  // tombstone bob
    store.Put("v:carol", "",  40);

    // Scan at ts=UINT64_MAX → alice and carol live, bob tombstoned
    auto scan = store.Scan("v:", UINT64_MAX);
    ASSERT_EQ(scan.size(), static_cast<size_t>(2), "I9: Scan returns 2 live 'v:' keys");
    bool found_alice = false, found_carol = false, found_bob = false;
    for (const auto& [k, v] : scan) {
        if (k == "v:alice") found_alice = true;
        if (k == "v:carol") found_carol = true;
        if (k == "v:bob")   found_bob   = true;
    }
    ASSERT_TRUE(found_alice,  "I10: 'v:alice' appears in scan");
    ASSERT_TRUE(found_carol,  "I11: 'v:carol' appears in scan");
    ASSERT_FALSE(found_bob,   "I12: 'v:bob' (tombstoned) absent from scan");

    std::cout << "\n";
}

// ============================================================================
// main
// ============================================================================
int main() {
    std::cout << "====================================================\n";
    std::cout << " GraphLSM Phase 2 — Graph Abstraction Layer Tests\n";
    std::cout << "====================================================\n\n";

    TestKeyEncoding();
    TestMutations();
    TestSCCPrimaryScenario();
    TestSCCEdgeCases();
    TestMVCC();
    TestKVStoreInternals();

    std::cout << "====================================================\n";
    std::cout << " Results: "
              << g_passed << " / " << g_total << " tests passed";
    if (g_failed > 0) {
        std::cout << "  (" << g_failed << " FAILED)";
    }
    std::cout << "\n====================================================\n";

    return (g_failed == 0) ? 0 : 1;
}
