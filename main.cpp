// main.cpp
// GraphLSM Phase 4 - Temporal Dependency Scanner (final application)
// C++17, Windows MinGW compatible
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <algorithm>
#include <iomanip>
#include <map>
#include <optional>

#include "GraphLayer.h"
#include "TimeTravel.h"

using namespace graphlsm;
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

        const auto& ts_map = kit->second;
        auto it = ts_map.upper_bound(read_timestamp);
        if (it == ts_map.begin()) return std::nullopt;
        --it;

        if (it->second.is_tombstone) return std::nullopt;
        return it->second.value;
    }

    std::vector<std::pair<std::string, std::string>>
    Scan(const std::string& prefix, uint64_t read_timestamp) const override
    {
        std::vector<std::pair<std::string, std::string>> result;
        for (const auto& [key, ts_map] : versions_) {
            if (key.size() < prefix.size()) continue;
            if (key.substr(0, prefix.size()) != prefix) continue;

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
    size_t total_key_count() const { return versions_.size(); }

private:
    struct VersionEntry {
        std::string value;
        bool        is_tombstone;
    };
    std::map<std::string, std::map<uint64_t, VersionEntry>> versions_;
    int flush_count_;
};
static std::string module_name(const std::string& id) {
    bool numeric = !id.empty() && std::all_of(id.begin(), id.end(), ::isdigit);
    if (numeric) {
        int n = std::stoi(id);
        char letter = static_cast<char>('A' + std::max(0, n - 1));
        std::string name = "Module";
        name.push_back(letter);
        return name;
    }
    return id;
}

static void print_separator() {
    std::cout << "------------------------------------------------------------\n";
}

// FIX: Changed from std::string to uint64_t to match Phase 3's internal NodeId types
static std::vector<uint64_t> collect_nodes_at(const IGraphDB& db, uint64_t ts) {
    std::vector<uint64_t> out;
    for (const auto& nid : db.ListAllNodeIDs()) {
        if (db.NodeExistsAt(nid, ts)) out.push_back(nid);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// FIX: Changed from std::string pairs to uint64_t pairs
static std::vector<std::pair<uint64_t, uint64_t>> collect_edges_at(const IGraphDB& db, uint64_t ts) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (const auto& e : db.ListAllEdges()) {
        if (db.EdgeExistsAt(e.first, e.second, ts)) {
            if (db.NodeExistsAt(e.first, ts) && db.NodeExistsAt(e.second, ts)) {
                out.emplace_back(e.first, e.second);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// FIX: Accepts uint64_t and safely converts to std::string for printing
static void print_nodes(const std::vector<uint64_t>& nodes) {
    if (nodes.empty()) {
        std::cout << "  (none)\n";
        return;
    }
    for (auto n : nodes) {
        std::cout << "  - " << module_name(std::to_string(n)) << " (id=\"" << n << "\")\n";
    }
}

// FIX: Accepts uint64_t pairs and safely converts to std::string for printing
static void print_edges(const std::vector<std::pair<uint64_t, uint64_t>>& edges) {
    if (edges.empty()) {
        std::cout << "  (none)\n";
        return;
    }
    for (const auto& e : edges) {
        std::cout << "  - " << module_name(std::to_string(e.first)) << " -> " << module_name(std::to_string(e.second))
                  << " (\"" << e.first << "\" -> \"" << e.second << "\")\n";
    }
}

template<typename SCCContainer>
static void print_sccs(const SCCContainer& sccs) {
    bool any = false;
    size_t idx = 1;
    for (const auto& comp : sccs) {
        if (comp.size() <= 1) continue;
        any = true;
        std::cout << "  SCC #" << idx++ << " (size=" << comp.size() << "): ";
        for (size_t i = 0; i < comp.size(); ++i) {
            // FIX: Safely convert uint64_t component IDs to string
            std::cout << module_name(std::to_string(comp[i]));
            if (i + 1 < comp.size()) std::cout << " -> ";
        }
        std::cout << "\n";
    }
    if (!any) {
        std::cout << "  No circular dependencies detected.\n";
    }
}

static void ingest_mock_history(GraphDB& graph) {
    const std::string A = "1";
    const std::string B = "2";
    const std::string C = "3";
    const std::string D = "4";

    graph.AddNode(A);
    graph.AddNode(B);
    graph.AddNode(C);

    graph.AddEdge(A, B);
    graph.AddEdge(B, C);

    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    graph.AddEdge(C, A);

    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    graph.AddNode(D);
    graph.AddEdge(C, D);
    graph.AddEdge(B, A);

    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    graph.RemoveEdge(C, A);
    graph.RemoveEdge(B, A);

    std::cout << "[Ingest] Mock dependency history injected (string IDs used).\n";
}

// FIX: Accepts GraphDB as a template or forcefully casts to interface if inherited
template <typename DBType>
static void analyze_snapshots(const DBType& db, const std::vector<uint64_t>& timestamps) {
    std::cout << "\nTemporal Dependency Scanner Report\n";
    print_separator();

    for (auto ts : timestamps) {
        std::cout << "Snapshot at timestamp: " << ts << "\n";
        print_separator();

        auto nodes = collect_nodes_at(reinterpret_cast<const IGraphDB&>(db), ts);
        std::cout << "Nodes present (" << nodes.size() << "):\n";
        print_nodes(nodes);

        auto edges = collect_edges_at(reinterpret_cast<const IGraphDB&>(db), ts);
        std::cout << "Edges present (" << edges.size() << "):\n";
        print_edges(edges);

        TemporalGraphView view(reinterpret_cast<const IGraphDB&>(db), ts);
        auto sccs = view.FindCyclesAt();

        std::cout << "Circular dependencies (SCCs size > 1):\n";
        print_sccs(sccs);

        print_separator();
        std::cout << "\n";
    }
}

int main(int argc, char** argv) {
    // Suppress unused parameter warnings
    (void)argc;
    (void)argv;

    std::cout << "GraphLSM Temporal Dependency Scanner (Phase 4)\n";
    std::cout << "C++17 | Windows MinGW compatible\n\n";

    // FIX: Removed the hallucinated 'graphlsm::' namespace from the Phase 2 classes
    InMemoryKVStore store;
    GraphDB graph(&store);

    // Capture real timestamps by querying the clock directly
    auto get_current_ts = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };

    uint64_t t1 = get_current_ts();
    ingest_mock_history(graph); 
    uint64_t t2 = get_current_ts();

    // Now query the graph at exactly the time it finished writing
    std::vector<uint64_t> snapshots = {t1, t2};
    analyze_snapshots(graph, snapshots);

    std::cout << "Analysis complete.\n";
    return 0;
}