#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "msa.hpp"

namespace sylvaml {

static constexpr double BL_MIN = 1e-6;
static constexpr double BL_MAX = 10.0;

struct Edge {
    int u = -1;
    int v = -1;
    int su = -1; // slot in u pointing to v
    int sv = -1; // slot in v pointing to u
    double len = 0.1;
};

struct Tree {
    int n_taxa = 0;      // active unique taxa (0 .. n_taxa-1)
    int n_nodes = 0;     // 2*n_taxa - 2 (when full)
    int n_edges = 0;     // 2*n_taxa - 3 (when full)
    int cur_nodes = 0;   // active nodes during stepwise addition
    int cur_edges = 0;   // active edges during stepwise addition

    std::vector<int> deg;                    // 1 for tip, 3 for internal
    std::vector<std::array<int, 3>> nbr;     // neighbor node id
    std::vector<std::array<int, 3>> eid;     // edge id
    std::vector<std::array<int, 3>> rslot;   // slot in neighbor pointing back
    std::vector<Edge> edges;

    void allocate(int n) {
        n_taxa = n;
        n_nodes = (n >= 3) ? (2 * n - 2) : n;
        n_edges = (n >= 3) ? (2 * n - 3) : std::max(0, n - 1);
        cur_nodes = 0;
        cur_edges = 0;
        deg.assign(n_nodes, 0);
        nbr.assign(n_nodes, {-1, -1, -1});
        eid.assign(n_nodes, {-1, -1, -1});
        rslot.assign(n_nodes, {-1, -1, -1});
        edges.assign(n_edges, Edge{});
    }

    inline bool is_tip(int u) const { return u < n_taxa; }

    inline void connect(int u, int su, int v, int sv, int e, double length) {
        length = std::clamp(length, BL_MIN, BL_MAX);
        nbr[u][su] = v;
        eid[u][su] = e;
        rslot[u][su] = sv;
        nbr[v][sv] = u;
        eid[v][sv] = e;
        rslot[v][sv] = su;
        edges[e] = Edge{u, v, su, sv, length};
    }

    // Initialize a 3-taxon star tree on leaves t0, t1, t2 using internal node n_taxa
    void init_star3(int t0, int t1, int t2, double l0 = 0.1, double l1 = 0.1, double l2 = 0.1) {
        int c = n_taxa;
        deg[t0] = deg[t1] = deg[t2] = 1;
        deg[c] = 3;
        connect(t0, 0, c, 0, 0, l0);
        connect(t1, 0, c, 1, 1, l1);
        connect(t2, 0, c, 2, 2, l2);
        cur_nodes = n_taxa + 1; // next internal node ID
        cur_edges = 3;
    }

    // Insert leaf into existing edge e by creating internal node w = cur_nodes++
    // Returns newly created internal node w, and populates new edge IDs:
    // edge e stays (u, w), new edge e_v = (w, v), new edge e_leaf = (w, leaf).
    int insert_leaf_on_edge(int leaf, int e, double len_leaf = 0.1, double frac = 0.5) {
        int w = cur_nodes++;
        int e_v = cur_edges++;
        int e_leaf = cur_edges++;
        deg[leaf] = 1;
        deg[w] = 3;

        int u = edges[e].u;
        int v = edges[e].v;
        int su = edges[e].su;
        int sv = edges[e].sv;
        double old_len = edges[e].len;

        connect(u, su, w, 0, e, std::max(BL_MIN, old_len * frac));
        connect(v, sv, w, 1, e_v, std::max(BL_MIN, old_len * (1.0 - frac)));
        connect(leaf, 0, w, 2, e_leaf, len_leaf);
        return w;
    }

    // Helper: get the other two slots of an internal node given slot s0
    static inline void other_slots(int s0, int& s1, int& s2) {
        if (s0 == 0) { s1 = 1; s2 = 2; }
        else if (s0 == 1) { s1 = 0; s2 = 2; }
        else { s1 = 0; s2 = 1; }
    }

    // Apply NNI across internal edge e = (u, v).
    // Let u's other slots be (su1, su2) and v's other slots be (sv1, sv2).
    // swap_type == 0: swap subtree at (u, su1) with subtree at (v, sv1)
    // swap_type == 1: swap subtree at (u, su1) with subtree at (v, sv2)
    void apply_nni(int e, int swap_type) {
        int u = edges[e].u;
        int v = edges[e].v;
        int su0 = edges[e].su;
        int sv0 = edges[e].sv;
        int su1, su2, sv1, sv2;
        other_slots(su0, su1, su2);
        other_slots(sv0, sv1, sv2);

        int sv_pick = (swap_type == 0) ? sv1 : sv2;

        int a = nbr[u][su1];
        int ea = eid[u][su1];
        int ra = rslot[u][su1];
        double la = edges[ea].len;

        int c = nbr[v][sv_pick];
        int ec = eid[v][sv_pick];
        int rc = rslot[v][sv_pick];
        double lc = edges[ec].len;

        connect(u, su1, c, rc, ec, lc);
        connect(v, sv_pick, a, ra, ea, la);
    }

    // Apply SPR move:
    // Edge e_prune connects subtree root x and internal attachment node p.
    // p's other two edges (e_a to a, e_b to b) merge into e_a connecting (a, b) with len_merged.
    // target_edge = (tu, tv) is split by inserting p:
    //   target_edge connects (tu, p) with len_t1
    //   e_b connects (tv, p) with len_t2
    //   e_prune stays (x, p) with len_prune.
    // Returns merged_edge (= e_a) and new_split_edge (= e_b).
    void apply_spr(int e_prune, int p, int target_edge,
                   double len_prune, double len_t1, double len_t2, double len_merged) {
        int sp_x = (edges[e_prune].u == p) ? edges[e_prune].su : edges[e_prune].sv;
        int sp_a, sp_b;
        other_slots(sp_x, sp_a, sp_b);

        int a = nbr[p][sp_a], ea = eid[p][sp_a], ra = rslot[p][sp_a];
        int b = nbr[p][sp_b], eb = eid[p][sp_b], rb = rslot[p][sp_b];

        assert(target_edge != e_prune && target_edge != ea && target_edge != eb);

        // First record target_edge endpoints BEFORE modifying (a, b)
        // Note: target_edge might be adjacent to a or b, which is completely fine because
        // ra/rb are distinct slots from target_edge's slots!
        int tu = edges[target_edge].u;
        int tv = edges[target_edge].v;
        int stu = edges[target_edge].su;
        int stv = edges[target_edge].sv;

        // 1. Merge (a, p, b) into edge ea = (a, b)
        connect(a, ra, b, rb, ea, len_merged);

        // 2. Split target_edge = (tu, tv) with node p using target_edge and freed edge eb
        connect(tu, stu, p, sp_a, target_edge, len_t1);
        connect(tv, stv, p, sp_b, eb, len_t2);
        edges[e_prune].len = std::clamp(len_prune, BL_MIN, BL_MAX);
    }

    // Verify full tree structural invariants (for testing & debugging)
    void verify() const {
        if (n_taxa < 3) return;
        for (int i = 0; i < n_taxa; ++i) {
            if (deg[i] != 1) throw std::runtime_error("Tip degree != 1");
        }
        for (int i = n_taxa; i < n_nodes; ++i) {
            if (deg[i] != 3) throw std::runtime_error("Internal degree != 3");
        }
        for (int e = 0; e < n_edges; ++e) {
            const auto& ed = edges[e];
            if (nbr[ed.u][ed.su] != ed.v || nbr[ed.v][ed.sv] != ed.u ||
                eid[ed.u][ed.su] != e || eid[ed.v][ed.sv] != e ||
                rslot[ed.u][ed.su] != ed.sv || rslot[ed.v][ed.sv] != ed.su) {
                throw std::runtime_error("Tree adjacency mismatch on edge " + std::to_string(e));
            }
        }
        // BFS connectivity check
        std::vector<uint8_t> vis(n_nodes, 0);
        std::vector<int> q;
        q.reserve(n_nodes);
        q.push_back(0);
        vis[0] = 1;
        size_t head = 0;
        while (head < q.size()) {
            int u = q[head++];
            for (int s = 0; s < deg[u]; ++s) {
                int v = nbr[u][s];
                if (!vis[v]) {
                    vis[v] = 1;
                    q.push_back(v);
                }
            }
        }
        if (static_cast<int>(q.size()) != n_nodes) {
            throw std::runtime_error("Tree disconnected: visited " + std::to_string(q.size()) +
                                     " of " + std::to_string(n_nodes));
        }
    }

    static std::string format_label(const std::string& name) {
        bool need_quote = name.empty();
        for (char c : name) {
            if (c == '(' || c == ')' || c == ':' || c == ';' || c == ',' ||
                c == '[' || c == ']' || c == '\'' || std::isspace(static_cast<unsigned char>(c))) {
                need_quote = true;
                break;
            }
        }
        if (!need_quote) return name;
        std::string out = "'";
        for (char c : name) {
            if (c == '\'') out += "''";
            else out += c;
        }
        out += "'";
        return out;
    }

    static void append_group_newick(std::string& out, const std::vector<int>& members,
                                    const std::vector<std::string>& orig_names) {
        if (members.size() == 1) {
            out += format_label(orig_names[members[0]]);
            return;
        }
        // Build balanced binary clade over duplicate members with 1e-6 branch lengths (iteratively)
        struct Frame { int l, r, stage; };
        std::vector<Frame> st;
        st.push_back({0, static_cast<int>(members.size()), 0});
        while (!st.empty()) {
            auto f = st.back();
            st.pop_back();
            if (f.r - f.l == 1) {
                out += format_label(orig_names[members[f.l]]);
            } else if (f.stage == 0) {
                int mid = (f.l + f.r) / 2;
                out += '(';
                st.push_back({f.l, f.r, 2});
                st.push_back({mid, f.r, 0});
                st.push_back({f.l, f.r, 1});
                st.push_back({f.l, mid, 0});
            } else if (f.stage == 1) {
                out += ":0.0000010,";
            } else {
                out += ":0.0000010)";
            }
        }
    }

    // Iterative unrooted binary Newick serializer (never overflows stack even on 10k caterpillars!)
    std::string to_newick(const MSA& msa) const {
        char buf[64];
        auto fmt_len = [&](double x) {
            std::snprintf(buf, sizeof(buf), "%.7f", std::max(BL_MIN, x));
            return std::string(buf);
        };

        // Handle tiny unique taxon counts cleanly (while expanding duplicates!)
        if (msa.n_orig_taxa == 1) {
            return format_label(msa.orig_names[0]) + ";";
        }
        if (msa.n_taxa == 1) {
            // All sequences identical: produce unrooted binary tree over orig_names
            if (msa.n_orig_taxa == 2) {
                return "(" + format_label(msa.orig_names[0]) + ":0.0000010," +
                       format_label(msa.orig_names[1]) + ":0.0000010);";
            }
            // Trifurcation at root with 3 balanced subtrees
            int n = msa.n_orig_taxa;
            int a = n / 3, b = (2 * n) / 3;
            std::vector<int> m0(msa.group_members[0].begin(), msa.group_members[0].begin() + a);
            std::vector<int> m1(msa.group_members[0].begin() + a, msa.group_members[0].begin() + b);
            std::vector<int> m2(msa.group_members[0].begin() + b, msa.group_members[0].end());
            std::string out = "(";
            append_group_newick(out, m0, msa.orig_names); out += ":0.0000010,";
            append_group_newick(out, m1, msa.orig_names); out += ":0.0000010,";
            append_group_newick(out, m2, msa.orig_names); out += ":0.0000010);";
            return out;
        }
        if (msa.n_taxa == 2) {
            std::string out = "(";
            double len = (n_edges > 0) ? edges[0].len : 0.1;
            append_group_newick(out, msa.group_members[0], msa.orig_names);
            out += ":" + fmt_len(0.5 * len) + ",";
            append_group_newick(out, msa.group_members[1], msa.orig_names);
            out += ":" + fmt_len(0.5 * len) + ");";
            return out;
        }

        // Standard unrooted binary tree (n_taxa >= 3): root output as trifurcation at the tree centroid
        // to minimize maximum Newick nesting depth (friendly to recursive parsers on 10k-taxon trees!).
        int root = n_taxa;
        if (n_nodes > 4) {
            std::vector<int> parent(n_nodes, -1), order;
            order.reserve(n_nodes);
            order.push_back(n_taxa);
            parent[n_taxa] = n_taxa;
            for (size_t i = 0; i < order.size(); ++i) {
                int u = order[i];
                for (int s = 0; s < deg[u]; ++s) {
                    int v = nbr[u][s];
                    if (parent[v] == -1) { parent[v] = u; order.push_back(v); }
                }
            }
            std::vector<int> sub(n_nodes, 1);
            int best_c = n_taxa, best_max = n_nodes;
            for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
                int u = order[i];
                int mx = 0;
                for (int s = 0; s < deg[u]; ++s) {
                    int v = nbr[u][s];
                    if (v != parent[u]) { sub[u] += sub[v]; mx = std::max(mx, sub[v]); }
                }
                mx = std::max(mx, n_nodes - sub[u]);
                if (!is_tip(u) && mx < best_max) { best_max = mx; best_c = u; }
            }
            root = best_c;
        }
        struct Frame {
            int node;
            int parent;
            double in_len;
            int stage; // 0: enter, 1: comma1, 2: comma2 (root only), 3: close
        };
        std::string out;
        out.reserve(static_cast<size_t>(msa.n_orig_taxa) * 28);
        std::vector<Frame> st;
        st.reserve(n_nodes * 2);

        // Push root children
        int c0 = nbr[root][0], c1 = nbr[root][1], c2 = nbr[root][2];
        double l0 = edges[eid[root][0]].len;
        double l1 = edges[eid[root][1]].len;
        double l2 = edges[eid[root][2]].len;

        out += '(';
        st.push_back({root, -1, 0.0, 3});
        st.push_back({c2, root, l2, 0});
        st.push_back({root, -1, 0.0, 1});
        st.push_back({c1, root, l1, 0});
        st.push_back({root, -1, 0.0, 1});
        st.push_back({c0, root, l0, 0});

        while (!st.empty()) {
            Frame f = st.back();
            st.pop_back();
            if (f.stage == 1) {
                out += ',';
            } else if (f.stage == 3) {
                out += ')';
                if (f.parent != -1) {
                    out += ':';
                    out += fmt_len(f.in_len);
                }
            } else {
                // stage == 0
                if (is_tip(f.node)) {
                    append_group_newick(out, msa.group_members[f.node], msa.orig_names);
                    out += ':';
                    out += fmt_len(f.in_len);
                } else {
                    // Find the two children != f.parent
                    int ch[2];
                    double cl[2];
                    int k = 0;
                    for (int s = 0; s < 3; ++s) {
                        if (nbr[f.node][s] != f.parent) {
                            ch[k] = nbr[f.node][s];
                            cl[k] = edges[eid[f.node][s]].len;
                            ++k;
                        }
                    }
                    out += '(';
                    st.push_back({f.node, f.parent, f.in_len, 3});
                    st.push_back({ch[1], f.node, cl[1], 0});
                    st.push_back({f.node, f.parent, f.in_len, 1});
                    st.push_back({ch[0], f.node, cl[0], 0});
                }
            }
        }
        out += ';';
        return out;
    }
};

} // namespace sylvaml
