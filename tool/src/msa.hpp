#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sylvaml {

enum class Alphabet { DNA, AA };

struct MSA {
    Alphabet alphabet = Alphabet::DNA;
    int num_states = 4;        // 4 for DNA, 20 for AA
    int gap_state = 4;         // 4 for DNA, 20 for AA
    int num_tip_states = 15;   // 15 for DNA, 24 for AA

    // Original taxa (before collapsing strictly identical sequences)
    int n_orig_taxa = 0;
    std::vector<std::string> orig_names;

    // Active unique taxa (after collapsing strictly identical sequences)
    int n_taxa = 0;
    std::vector<std::vector<int>> group_members; // group_members[u] = list of orig taxon indices

    // Alignment length and compressed site patterns
    int orig_length = 0;
    int num_all_gap_cols = 0;
    int num_patterns = 0;
    int num_words = 0; // (num_patterns + 63) / 64

    std::vector<int> pat_weight;       // weight of each unique pattern
    std::vector<int8_t> pat_const;     // canonical state if constant (non-gap), else -1
    std::vector<uint8_t> tip_states;   // [n_taxa * num_patterns], row-major by taxon
    std::vector<uint64_t> tip_gap;     // [n_taxa * num_words], bit=1 iff gap/unknown
    std::vector<double> emp_freqs;     // [num_states], empirical stationary frequencies
    double gap_fraction = 0.0;

    // Bitmask of allowed canonical states for each tip_state_id
    std::vector<uint32_t> state_mask;

    // Parsimony-informative site data (bit-sliced across 64-site words!)
    // Only includes parsimony-informative patterns, expanded or weighted.
    int n_pars_pats = 0;
    int n_pars_words = 0;
    std::vector<int> pars_weight;      // [n_pars_pats]
    std::vector<uint64_t> pars_bits;   // [n_taxa * n_pars_words * num_states]
    // Order: taxon -> word -> state (actually better: taxon -> state -> word, or word-major)
    // We store [n_taxa][num_states][n_pars_words] for contiguous SIMD scan!
    std::vector<int> taxa_completeness_order; // taxa sorted by non-gap count descending

    static uint64_t hash_bytes(const uint8_t* data, size_t len, uint64_t seed = 0x9e3779b97f4a7c15ULL) {
        uint64_t h = seed ^ (len * 0xbf58476d1ce4e5b9ULL);
        for (size_t i = 0; i < len; ++i) {
            h ^= data[i];
            h *= 0x100000001b3ULL;
            h ^= (h >> 31);
        }
        return h;
    }

    static std::pair<std::vector<std::string>, std::vector<std::string>> read_fasta(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open FASTA file: " + path);

        std::vector<std::string> names;
        std::vector<std::string> seqs;
        std::string line;
        std::string cur_seq;
        bool has_seq = false;

        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '>') {
                if (has_seq) {
                    seqs.push_back(std::move(cur_seq));
                    cur_seq.clear();
                }
                // Extract taxon name: after '>', trim leading spaces, take up to first whitespace
                size_t s = 1;
                while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
                size_t e = s;
                while (e < line.size() && !std::isspace(static_cast<unsigned char>(line[e]))) ++e;
                names.push_back(line.substr(s, e - s));
                has_seq = true;
            } else {
                for (char c : line) {
                    if (!std::isspace(static_cast<unsigned char>(c))) {
                        cur_seq.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                    }
                }
            }
        }
        if (has_seq) {
            seqs.push_back(std::move(cur_seq));
        }
        if (names.empty()) throw std::runtime_error("Empty FASTA file: " + path);
        size_t L = seqs[0].size();
        for (size_t i = 1; i < seqs.size(); ++i) {
            if (seqs[i].size() != L) {
                throw std::runtime_error("Aligned sequences have unequal lengths: " +
                                         std::to_string(seqs[i].size()) + " vs " + std::to_string(L));
            }
        }
        return {std::move(names), std::move(seqs)};
    }

    static Alphabet detect_alphabet(const std::vector<std::string>& seqs) {
        uint64_t total_nongap = 0;
        uint64_t dna_core = 0;
        uint64_t aa_only = 0; // E, F, I, L, P, Q never occur in IUPAC DNA!
        // Sample up to ~2M chars for instant detection
        size_t step_t = std::max<size_t>(1, seqs.size() / 200);
        for (size_t i = 0; i < seqs.size(); i += step_t) {
            const auto& s = seqs[i];
            size_t step_c = std::max<size_t>(1, s.size() / 10000);
            for (size_t j = 0; j < s.size(); j += step_c) {
                char c = s[j];
                if (c == '-' || c == '.' || c == '?' || c == '*' || c == 'N' || c == 'X') continue;
                ++total_nongap;
                if (c == 'A' || c == 'C' || c == 'G' || c == 'T' || c == 'U') {
                    ++dna_core;
                } else if (c == 'E' || c == 'F' || c == 'I' || c == 'L' || c == 'P' || c == 'Q') {
                    ++aa_only;
                }
            }
        }
        if (total_nongap == 0) return Alphabet::DNA;
        double aa_only_frac = static_cast<double>(aa_only) / static_cast<double>(total_nongap);
        double dna_core_frac = static_cast<double>(dna_core) / static_cast<double>(total_nongap);
        if (aa_only_frac > 0.005 || dna_core_frac < 0.85) return Alphabet::AA;
        return Alphabet::DNA;
    }

    static void build_char_tables(Alphabet alpha, std::array<uint8_t, 256>& c2s,
                                  std::vector<uint32_t>& masks, int& nstates, int& gstate, int& ntips) {
        if (alpha == Alphabet::DNA) {
            nstates = 4;
            gstate = 4;
            ntips = 15;
            c2s.fill(4); // default gap/unknown
            c2s['A'] = 0; c2s['C'] = 1; c2s['G'] = 2; c2s['T'] = 3; c2s['U'] = 3;
            c2s['-'] = 4; c2s['.'] = 4; c2s['?'] = 4; c2s['N'] = 4; c2s['X'] = 4;
            c2s['R'] = 5;  // A|G
            c2s['Y'] = 6;  // C|T
            c2s['S'] = 7;  // C|G
            c2s['W'] = 8;  // A|T
            c2s['K'] = 9;  // G|T
            c2s['M'] = 10; // A|C
            c2s['B'] = 11; // C|G|T
            c2s['D'] = 12; // A|G|T
            c2s['H'] = 13; // A|C|T
            c2s['V'] = 14; // A|C|G
            masks = {
                1u << 0, 1u << 1, 1u << 2, 1u << 3,
                0xFu,                                       // 4: gap/N
                (1u<<0)|(1u<<2),                            // 5: R
                (1u<<1)|(1u<<3),                            // 6: Y
                (1u<<1)|(1u<<2),                            // 7: S
                (1u<<0)|(1u<<3),                            // 8: W
                (1u<<2)|(1u<<3),                            // 9: K
                (1u<<0)|(1u<<1),                            // 10: M
                (1u<<1)|(1u<<2)|(1u<<3),                    // 11: B
                (1u<<0)|(1u<<2)|(1u<<3),                    // 12: D
                (1u<<0)|(1u<<1)|(1u<<3),                    // 13: H
                (1u<<0)|(1u<<1)|(1u<<2)                     // 14: V
            };
        } else {
            // Standard PAML/LG order: A R N D C Q E G H I L K M F P S T W Y V
            nstates = 20;
            gstate = 20;
            ntips = 24;
            c2s.fill(20); // default gap/unknown
            const char* aa = "ARNDCQEGHILKMFPSTWYV";
            for (int i = 0; i < 20; ++i) c2s[static_cast<uint8_t>(aa[i])] = static_cast<uint8_t>(i);
            c2s['B'] = 21; // D(3) | N(2)
            c2s['Z'] = 22; // E(6) | Q(5)
            c2s['J'] = 23; // I(9) | L(10)
            masks.resize(24);
            for (int i = 0; i < 20; ++i) masks[i] = (1u << i);
            masks[20] = (1u << 20) - 1u;
            masks[21] = (1u << 2) | (1u << 3);
            masks[22] = (1u << 5) | (1u << 6);
            masks[23] = (1u << 9) | (1u << 10);
        }
    }

    static MSA load(const std::string& path) {
        MSA m;
        auto [names, seqs] = read_fasta(path);
        m.n_orig_taxa = static_cast<int>(names.size());
        m.orig_names = std::move(names);
        m.orig_length = static_cast<int>(seqs[0].size());
        m.alphabet = detect_alphabet(seqs);

        std::array<uint8_t, 256> c2s;
        build_char_tables(m.alphabet, c2s, m.state_mask, m.num_states, m.gap_state, m.num_tip_states);

        // Encode all original sequences
        std::vector<std::vector<uint8_t>> encoded(m.n_orig_taxa, std::vector<uint8_t>(m.orig_length));
        std::vector<double> counts(m.num_states, 0.0);
        uint64_t total_cells = static_cast<uint64_t>(m.n_orig_taxa) * static_cast<uint64_t>(m.orig_length);
        uint64_t gap_cells = 0;

        for (int i = 0; i < m.n_orig_taxa; ++i) {
            const auto& s = seqs[i];
            auto& dst = encoded[i];
            for (int c = 0; c < m.orig_length; ++c) {
                uint8_t st = c2s[static_cast<uint8_t>(s[c])];
                dst[c] = st;
                if (st < m.num_states) {
                    counts[st] += 1.0;
                } else if (st == m.gap_state) {
                    ++gap_cells;
                }
            }
        }
        m.gap_fraction = total_cells ? static_cast<double>(gap_cells) / static_cast<double>(total_cells) : 0.0;
        seqs.clear();
        seqs.shrink_to_fit();

        // Empirical frequencies (with tiny pseudocount safeguard so no state has 0 freq)
        m.emp_freqs.resize(m.num_states);
        double csum = 0.0;
        for (int s = 0; s < m.num_states; ++s) csum += counts[s];
        if (csum <= 0.0) {
            std::fill(m.emp_freqs.begin(), m.emp_freqs.end(), 1.0 / m.num_states);
        } else {
            double total_f = 0.0;
            for (int s = 0; s < m.num_states; ++s) {
                m.emp_freqs[s] = std::max(counts[s] / csum, 1e-5);
                total_f += m.emp_freqs[s];
            }
            for (int s = 0; s < m.num_states; ++s) m.emp_freqs[s] /= total_f;
        }

        // Collapse strictly identical encoded sequences (including identical gap positions!)
        {
            std::unordered_map<uint64_t, std::vector<int>> buckets;
            buckets.reserve(m.n_orig_taxa * 2);
            for (int i = 0; i < m.n_orig_taxa; ++i) {
                uint64_t h = hash_bytes(encoded[i].data(), encoded[i].size());
                auto& b = buckets[h];
                int found = -1;
                for (int g : b) {
                    int rep = m.group_members[g][0];
                    if (encoded[rep] == encoded[i]) {
                        found = g;
                        break;
                    }
                }
                if (found >= 0) {
                    m.group_members[found].push_back(i);
                } else {
                    int g = static_cast<int>(m.group_members.size());
                    m.group_members.push_back({i});
                    b.push_back(g);
                }
            }
        }
        m.n_taxa = static_cast<int>(m.group_members.size());

        // Representative sequences
        std::vector<const uint8_t*> rep_seq(m.n_taxa);
        for (int u = 0; u < m.n_taxa; ++u) {
            rep_seq[u] = encoded[m.group_members[u][0]].data();
        }

        // Compress columns into unique site patterns
        struct RawPat {
            std::vector<uint8_t> col;
            int weight = 0;
            int first_col = 0;
            int8_t const_state = -1;
            uint64_t gap_sig = 0;
            bool has_gap = false;
        };

        // Pick up to 64 evenly-spaced taxa to form a gap-locality signature
        std::vector<int> sig_taxa;
        for (int b = 0; b < 64 && b < m.n_taxa; ++b) {
            sig_taxa.push_back((b * m.n_taxa) / std::min(64, m.n_taxa));
        }

        std::vector<RawPat> raw_pats;
        raw_pats.reserve(std::min(m.orig_length, 65536));
        std::unordered_map<uint64_t, std::vector<int>> col_map;
        col_map.reserve(std::min(m.orig_length * 2, 131072));
        std::vector<uint8_t> tmp_col(m.n_taxa);

        for (int c = 0; c < m.orig_length; ++c) {
            bool all_gap = true;
            bool has_gap = false;
            int first_canon = -1;
            bool is_const = true;
            for (int u = 0; u < m.n_taxa; ++u) {
                uint8_t st = rep_seq[u][c];
                tmp_col[u] = st;
                if (st == m.gap_state) {
                    has_gap = true;
                } else {
                    all_gap = false;
                    if (st >= m.num_states) {
                        is_const = false;
                    } else if (first_canon == -1) {
                        first_canon = st;
                    } else if (first_canon != st) {
                        is_const = false;
                    }
                }
            }
            if (all_gap) {
                ++m.num_all_gap_cols;
                continue;
            }
            uint64_t h = hash_bytes(tmp_col.data(), m.n_taxa);
            auto& bucket = col_map[h];
            int pid = -1;
            for (int idx : bucket) {
                if (raw_pats[idx].col == tmp_col) {
                    pid = idx;
                    break;
                }
            }
            if (pid >= 0) {
                raw_pats[pid].weight += 1;
            } else {
                pid = static_cast<int>(raw_pats.size());
                RawPat rp;
                rp.col = tmp_col;
                rp.weight = 1;
                rp.first_col = c;
                rp.const_state = (is_const && first_canon >= 0) ? static_cast<int8_t>(first_canon) : -1;
                rp.has_gap = has_gap;
                uint64_t gsig = 0;
                for (size_t b = 0; b < sig_taxa.size(); ++b) {
                    if (tmp_col[sig_taxa[b]] == m.gap_state) gsig |= (1ULL << b);
                }
                rp.gap_sig = gsig;
                raw_pats.push_back(std::move(rp));
                bucket.push_back(pid);
            }
        }
        encoded.clear();
        encoded.shrink_to_fit();

        // Order unique patterns: gap-free first, then clustered by gap_sig and original column order!
        // This preserves gene-block locality in concatenated supermatrices so 64-site gap words skip entire genes!
        std::vector<int> order(raw_pats.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const auto& pa = raw_pats[a];
            const auto& pb = raw_pats[b];
            if (pa.has_gap != pb.has_gap) return !pa.has_gap;
            if (pa.gap_sig != pb.gap_sig) return pa.gap_sig < pb.gap_sig;
            return pa.first_col < pb.first_col;
        });

        m.num_patterns = static_cast<int>(raw_pats.size());
        m.num_words = (m.num_patterns + 63) / 64;
        m.pat_weight.resize(m.num_patterns);
        m.pat_const.resize(m.num_patterns);
        m.tip_states.assign(static_cast<size_t>(m.n_taxa) * m.num_patterns, static_cast<uint8_t>(m.gap_state));
        m.tip_gap.assign(static_cast<size_t>(m.n_taxa) * m.num_words, 0ULL);

        std::vector<int> nongap_cnt(m.n_taxa, 0);
        for (int p = 0; p < m.num_patterns; ++p) {
            const auto& rp = raw_pats[order[p]];
            m.pat_weight[p] = rp.weight;
            m.pat_const[p] = rp.const_state;
            int w = p >> 6;
            uint64_t bit = 1ULL << (p & 63);
            for (int u = 0; u < m.n_taxa; ++u) {
                uint8_t st = rp.col[u];
                m.tip_states[static_cast<size_t>(u) * m.num_patterns + p] = st;
                if (st == m.gap_state) {
                    m.tip_gap[static_cast<size_t>(u) * m.num_words + w] |= bit;
                } else {
                    nongap_cnt[u] += rp.weight;
                }
            }
        }
        // Pad trailing bits beyond num_patterns in the last word with 1 (all-gap) so word-level skips stay safe!
        if (m.num_words > 0) {
            int rem = m.num_patterns & 63;
            if (rem != 0) {
                uint64_t pad_mask = ~((1ULL << rem) - 1ULL);
                for (int u = 0; u < m.n_taxa; ++u) {
                    m.tip_gap[static_cast<size_t>(u) * m.num_words + (m.num_words - 1)] |= pad_mask;
                }
            }
        }

        // Order taxa by completeness (descending non-gap columns) for stepwise addition backbone!
        m.taxa_completeness_order.resize(m.n_taxa);
        std::iota(m.taxa_completeness_order.begin(), m.taxa_completeness_order.end(), 0);
        std::stable_sort(m.taxa_completeness_order.begin(), m.taxa_completeness_order.end(),
                         [&](int a, int b) { return nongap_cnt[a] > nongap_cnt[b]; });

        // Build parsimony-informative bit-sliced patterns!
        // A pattern is parsimony-informative if >= 2 distinct canonical states each appear >= 2 times.
        std::vector<int> inf_pats;
        inf_pats.reserve(m.num_patterns);
        std::vector<int> st_cnt(m.num_states);
        for (int p = 0; p < m.num_patterns; ++p) {
            std::fill(st_cnt.begin(), st_cnt.end(), 0);
            for (int u = 0; u < m.n_taxa; ++u) {
                uint8_t st = m.tip_states[static_cast<size_t>(u) * m.num_patterns + p];
                if (st < m.num_states) ++st_cnt[st];
            }
            int ge2 = 0;
            for (int s = 0; s < m.num_states; ++s) {
                if (st_cnt[s] >= 2) ++ge2;
            }
            if (ge2 >= 2) inf_pats.push_back(p);
        }
        // Fallback if very few informative patterns (e.g. tiny/near-constant MSA): include all non-constant patterns
        if (inf_pats.size() < 16) {
            inf_pats.clear();
            for (int p = 0; p < m.num_patterns; ++p) {
                if (m.pat_const[p] < 0) inf_pats.push_back(p);
            }
        }
        if (inf_pats.empty() && m.num_patterns > 0) {
            inf_pats.push_back(0);
        }

        // Sort informative patterns by weight descending (actually grouping weight==1 together enables pure popcount!)
        // Even better: expand patterns with small weight? No, keeping unique patterns with weights or
        // splitting into weight-1 block (pure 64-bit popcount!) + weighted tail!
        // Let's sort so weight == 1 comes FIRST, then weight > 1!
        std::stable_sort(inf_pats.begin(), inf_pats.end(), [&](int a, int b) {
            return (m.pat_weight[a] == 1) > (m.pat_weight[b] == 1);
        });

        m.n_pars_pats = static_cast<int>(inf_pats.size());
        m.n_pars_words = (m.n_pars_pats + 63) / 64;
        m.pars_weight.resize(m.n_pars_pats);
        m.pars_bits.assign(static_cast<size_t>(m.n_taxa) * m.num_states * m.n_pars_words, 0ULL);

        for (int idx = 0; idx < m.n_pars_pats; ++idx) {
            int p = inf_pats[idx];
            m.pars_weight[idx] = m.pat_weight[p];
            int w = idx >> 6;
            uint64_t bit = 1ULL << (idx & 63);
            for (int u = 0; u < m.n_taxa; ++u) {
                uint8_t st = m.tip_states[static_cast<size_t>(u) * m.num_patterns + p];
                uint32_t mask = m.state_mask[st];
                size_t base = static_cast<size_t>(u) * m.num_states * m.n_pars_words;
                for (int s = 0; s < m.num_states; ++s) {
                    if (mask & (1u << s)) {
                        m.pars_bits[base + static_cast<size_t>(s) * m.n_pars_words + w] |= bit;
                    }
                }
            }
        }
        // Pad trailing bits in last parsimony word with all-1s (wildcard = 0 parsimony cost!)
        if (m.n_pars_words > 0) {
            int rem = m.n_pars_pats & 63;
            if (rem != 0) {
                uint64_t pad_mask = ~((1ULL << rem) - 1ULL);
                for (int u = 0; u < m.n_taxa; ++u) {
                    size_t base = static_cast<size_t>(u) * m.num_states * m.n_pars_words;
                    for (int s = 0; s < m.num_states; ++s) {
                        m.pars_bits[base + static_cast<size_t>(s) * m.n_pars_words + (m.n_pars_words - 1)] |= pad_mask;
                    }
                }
            }
        }

        return m;
    }
};

} // namespace sylvaml
