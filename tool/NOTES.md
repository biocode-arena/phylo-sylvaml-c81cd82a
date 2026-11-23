# SylvaML (v0.1.0) — Technical Notes

**SylvaML** is an original, dependency-free C++20 maximum-likelihood (ML) phylogenetic tree inference tool optimized for multi-core x86-64 CPUs (AVX2/FMA + OpenMP). It builds from source offline via `treebuild/build.sh` and runs via `treebuild/run.sh <msa.fasta> <out.nwk> <threads>`.

---

## 1. Algorithm Overview

### 1.1 Input Parsing, Alphabet Detection & Locality-Preserving Compression (`src/msa.hpp`)
- **Streaming FASTA parser**: Handles wrapped multi-line FASTA, Windows/Unix line endings, and arbitrary taxon names (preserving underscores and quoting Newick-special characters only when required).
- **Alphabet auto-detection**: Samples non-gap residues to distinguish DNA/RNA (`A, C, G, T/U` plus full IUPAC ambiguity codes `R, Y, S, W, K, M, B, D, H, V, N`) from Protein (standard 20 amino acids in PAML/LG order `ARNDCQEGHILKMFPSTWYV` plus `B, Z, J, X`).
- **Identical-sequence collapsing**: Strictly identical encoded sequences (including identical gap patterns) are collapsed into a single representative taxon during ML inference, and re-expanded at output as balanced binary clades with minimum branch lengths (`1e-6`), guaranteeing an unrooted, fully resolved binary tree containing every input taxon without polytomies.
- **Locality-preserving site pattern compression**: Unique columns are deduplicated (recording site weights `pat_weight` and constant-site state `pat_const`), discarding all-gap columns. Remaining patterns are ordered with gap-free sites first, then clustered by a 64-taxon gap-presence bit signature (`gap_sig`) and original column index. In concatenated multi-gene supermatrices (up to 80%+ missing data), this preserves gene-block contiguity so 64-site bitmask gap skipping bypasses entire missing genes at once.
- **Bit-sliced parsimony patterns**: Parsimony-informative sites are packed into 64-site bit-sliced arrays `[n_taxa][M][n_pars_words]` with unit-weight patterns placed first for pure 256-bit AVX2 / hardware `POPCNT` Fitch scoring.

### 1.2 Substitution Models & Rate Heterogeneity (`src/model.hpp`)
- **DNA (`GTR+G4` / `GTR+I+G4`)**: Full 6-rate General Time Reversible (GTR) model with empirical base frequencies refined by ML during thorough model optimization. Initialized with a transition-biased HKY-like starting point (`rAG = rCT = 2.5`) rather than flat JC.
  - **Symmetric 6-rate + `ti/tv` optimization**: To eliminate slow diagonal-ridge zig-zagging when fixing a single reference rate (`rGT = 1`), `optimize_model` performs an initial 1D Brent jump along the joint transition/transversion multiplier `(rAG, rCT)`, then optimizes all 6 exchangeabilities `(rAC, rAG, rAT, rCG, rCT, rGT)` symmetrically (renormalizing `rGT = 1` after each step) and all 4 base frequencies symmetrically in log-space.
- **Protein (`LG+G4` / `LG+F+G4` / `LG+I+G4`)**: Exact empirical Le & Gascuel (2008) 20-state exchangeability matrix and equilibrium frequencies (verified: $\sum \pi_i = 1.000001$, unscaled mean rate $\mu = 1.0000028$).
  - Automatic **BIC selection** compares `LG+G4` against empirical-frequency `LG+F+G4` (`2 * delta_LL > 19 * ln(L)`), enabling accurate inference on compositionally shifted proteomes without overfitting standard LG alignments.
- **Among-site rate variation**:
  - **Yang (1994) discrete Gamma (`+G4`)**: Exact 4-category category means computed via regularized incomplete Gamma $P(\alpha, x)$ and safeguarded Newton-bisection inversion $P^{-1}(\alpha, p)$ (verified to 8 decimal places against SciPy across $\alpha \in [0.05, 50]$).
  - **Invariable sites (`+I`)**: Automatically tested via BIC (`2 * delta_LL > 2 * ln(L)`) whenever constant sites exceed 8% of the alignment, jointly adjusting `(pinv, alpha)` and rescaling variable category rates by $1 / (1 - p_{\text{inv}})$ so mean rate remains $1.0$.
- **Matrix exponentiation**: Symmetric Jacobi eigendecomposition of $S = \Pi^{1/2} Q \Pi^{-1/2}$ yields $P(t) = U \exp(\Lambda t) U^{-1}$ along with column-major `P_col`, pre-summed tip lookup tables `P_tip`, and eigenbasis projection tables `UinvT` / `tip_proj`.

### 1.3 Likelihood Engine & CPU Parallelism (`src/likelihood.hpp`)
- **Exact underflow prevention**: Per-(site, category) IEEE-754 power-of-2 exponent scaling (`int32_t` scale accumulators) prevents numerical underflow on arbitrarily deep or large (10,000-taxon) trees without expensive `log`/`exp` inside the pruning loop.
- **64-site bitmask all-gap shortcutting**: Each tip and internal CLV carries a `uint64_t` `all_gap` word bitmask (`dst_gap[w] = gap_u[w] & gap_v[w]`). When an entire 64-site word is all-gap in one or both children, the kernel skips matrix-vector multiplication completely (copying or propagating the non-gap side directly), yielding large speedups on 80%-gap concatenated supermatrices.
- **Dual CLV memory & parallelism architecture**:
  - **Mode B (`full_3view`, `site_omp=off`)**: Selected automatically when `3*(N-2)` CLVs fit within 12 GiB RAM. Stores all 3 directional CLVs per internal node, enabling **node/move-level OpenMP parallelism** across all threads (centroid-rooted level-parallel `eval_tree_like` and `refresh_all`, 3-color matching parallel branch optimization, simultaneous parallel NNI, and parallel batch Lazy ML-SPR) with minimal thread barrier overhead.
  - **Mode A (`compact`, `site_omp=on`)**: Selected automatically when `3*(N-2)` CLVs exceed 12 GiB (e.g., 500–1,250 taxa $\times$ 41,000 AA supermatrices). Stores only `N-2` CLVs (one per internal node, tracked by orientation `orient_c`), parallelizing Felsenstein pruning and spectral Newton-Raphson across 64-site blocks via OpenMP and using $O(\text{path})$ compact CLV invalidation (`invalidate_spr_path_compact`) during SPR moves.
- **Precision selection**: DNA (`M=4`) uses `double` (`f64`) CLVs throughout (unless compact CLVs exceed 24 GiB). Large Protein datasets (`N * P >= 80,000`) use `float` (`f32`) CLVs for 2x SIMD throughput and 2x lower RAM, while performing all spectral eigen-projections, analytic derivatives, Newton-Raphson updates, and log-likelihood accumulations in `double` (`f64`), matching full `f64` likelihoods to $< 3 \times 10^{-8}$ relative error.
- **AVX2 + FMA kernels**: Custom fused dual-accumulator 20-state `matvec_mul_20f` (Zen-3 FMA throughput optimized), unrolled 4-state DNA AVX2 `matvec_col_M`, and register-only horizontal reductions.
- **Eigenspace spectral Newton-Raphson**: Projects branch endpoint CLVs once into the $Q$ eigenbasis (`c[k] = (U^{-1} L_u)_k (U^{-1} L_v)_k`) — and pre-projects pruned subtrees (`PreProjectedCLV`) once across an entire SPR search — then evaluates exact $\ell(t), \ell'(t), \ell''(t)$ across all NR iterations with zero matrix-vector multiplies.

### 1.4 Starting Trees (`src/start_tree.hpp`)
- **Completeness-tiered bit-parallel Parsimony + Parsimony-SPR**: Builds 2–4 randomized stepwise-addition trees prioritizing taxa with higher site completeness for the early backbone, using 256-bit AVX2 Fitch scoring and early-termination vector propagation. Each starting tree is refined in parallel via exact DFS Parsimony-SPR.
- **Gamma-corrected BioNJ / Backbone-BioNJ**: For $N \le 2,000$, computes exact pairwise Gamma-corrected distances (Kimura/JC-Gamma for DNA, Poisson-Gamma for AA, with fallback handling for sparse pairwise overlap) and builds a variance-weighted BioNJ tree (Gascuel 1997). For $N > 2,000$, builds a 1,000-taxon BioNJ backbone over the most complete taxa, inserts all remaining taxa by exact bit-parallel Fitch stepwise addition, and refines via Parsimony-SPR.
- **Model-informed candidate selection**: All starting candidates are scored under ML after 2 fast branch-length rounds. When fast (`est_work <= 2e7`), SylvaML fits a coarse substitution model first and gives the top diverse alternative (explicitly pairing BioNJ against the best Parsimony tree) a fair quick-NNI comparison before selecting the search starting tree.

### 1.5 Five-Stage ML Tree Search Pipeline (`src/search.hpp`, `src/main.cpp`)
1. **Stage 1 — Diverse starting trees & candidate selection** (Parsimony+SPR + BioNJ / Backbone-BioNJ).
2. **Stage 2 — Model fitting & 2-stage NNI**: Coarse model optimization (including AA `+F` BIC test), fast 1-branch NNI followed by selective 5-branch NNI, thorough model optimization (6-rate GTR + ML base freqs + $\alpha$, and `+I` BIC test), and 3-color matching parallel branch-length optimization (`color_tree_edges`, guaranteeing zero adjacent-branch oscillation). During NNI, SylvaML records exact `edge_nni_drop[e] = cur_ll - max(LL_swap0, LL_swap1)` for every internal edge.
3. **Stage 3 — Adaptive escalating Lazy ML-SPR + Global Parsimony-Guided ML-SPR**:
   - **Lazy ML-SPR (`run_spr`)**: Prunes each subtree `(e_prune, p)` and searches outward by depth-bounded DFS with pre-projected pruned CLV (`PreProjectedCLV`), midpoint lazy branch screening, cliff-rejection pruning, and top-$K$ (`K=3`) full 3-branch `(tx, t1, t2)` verification. Exploits the exact topological identity between depth-1 SPR regrafts and NNI swaps to skip rock-solid edges (`edge_nni_drop > 2.8 * cutoff`) in $O(1)$ without CLV work. Mode B applies path-disjoint improving batches in parallel with binary-shrink verification fallback; Mode A traverses in Euler order with $O(\text{path})$ compact invalidation.
   - **Global Parsimony-Guided Long-Range ML-SPR (`run_global_parsimony_spr`)**: Ranks subtrees in $O(N)$ by current parsimony attachment cost, scans up to 400–800 worst-fitting subtrees in parallel for globally optimal parsimony regraft edges strictly outside the local ML-SPR radius, and evaluates each candidate in $O(\text{path})$ via ping-pong CLV path-walking with full 3-branch optimization (zero `invalidate_all()` on rejected targets).
   - **Adaptive convergence loop**: Escalates radius (`9 -> 12 -> 14` for $N \le 2500$, `7 -> 10 -> 12` for $N > 2500$) and cutoff across up to 3 macro-cycles, terminating immediately after cycle 0 once improving moves fall below `max(4, N / 400)`.
4. **Stage 4 — Parallel Stochastic Perturbation Ratchet**: On small/medium fast datasets (`N <= 1500`, `est_work <= 1.5e7`, elapsed `< 45s`), spawns independent OpenMP workers applying length-biased random NNI perturbations followed by local ML hill-climbing (NNI + SPR on small alignments, NNI on medium alignments), accepting improvements over multiple waves with early stopping.
5. **Stage 5 — Final polish & output**: Final thorough model optimization, tight 5-branch NNI (`eps = 1e-4`), 3-color parallel / Euler branch-length polish (`tol = 1e-5`), structural invariant check (`tree.verify()`), and centroid-rooted iterative binary Newick output (`tree.to_newick()`).

---

## 2. Research References

- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*, 17(6), 368–376.
- Fitch, W. M. (1971). Toward defining the course of evolution: minimum change for a specific tree topology. *Systematic Zoology*, 20(4), 406–416.
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites: approximate methods. *Journal of Molecular Evolution*, 39(3), 306–314.
- Gascuel, O. (1997). BIONJ: an improved version of the NJ algorithm based on a simple model of sequence data. *Molecular Biology and Evolution*, 14(7), 685–695.
- Hordijk, W., & Gascuel, O. (2005). Improving the efficiency of SPR moves in phylogenetic tree search methods based on maximum likelihood. *Bioinformatics*, 21(24), 4338–4347.
- Le, S. Q., & Gascuel, O. (2008). An improved general amino acid replacement matrix. *Molecular Biology and Evolution*, 25(7), 1307–1320.
- Guindon, S., Dufayard, J.-F., Lefort, V., Anisimova, M., Hordijk, W., & Gascuel, O. (2010). New algorithms and methods to estimate maximum-likelihood phylogenies: assessing the performance of PhyML 3.0. *Systematic Biology*, 59(3), 307–321.
- Price, M. N., Dehal, P. S., & Arkin, A. P. (2010). FastTree 2 – approximately maximum-likelihood trees for large alignments. *PLoS ONE*, 5(3), e9490.
- Stamatakis, A. (2014). RAxML version 8: a tool for phylogenetic analysis and post-analysis of large phylogenies. *Bioinformatics*, 30(9), 1312–1313.
- Nguyen, L.-T., Schmidt, H. A., von Haeseler, A., & Minh, B. Q. (2015). IQ-TREE: a fast and effective stochastic algorithm for estimating maximum-likelihood phylogenies. *Molecular Biology and Evolution*, 32(1), 268–274.
- Kozlov, A. M., Darriba, D., Flouri, T., Morel, B., & Stamatakis, A. (2019). RAxML-NG: a fast, scalable and user-friendly tool for maximum likelihood phylogenetic inference. *Bioinformatics*, 35(21), 4453–4455.
- Minh, B. Q., Schmidt, H. A., Chernomor, O., Schrempf, D., Woodhams, M. D., von Haeseler, A., & Lanfear, R. (2020). IQ-TREE 2: new models and efficient methods for phylogenetic inference in the genomic era. *Molecular Biology and Evolution*, 37(5), 1530–1534.

---

## 3. Development Verification & Measured Benchmarks

All measurements below were recorded on the development machine (AMD EPYC 7543, AVX2+FMA, 8 CPU threads, 64 GiB RAM, `g++ 15.3.0`) using the final SylvaML code. Accuracy (`RF` and `1 - nRF = 1 - RF / (2*(n-3))`) was computed by an independent pure-Python unrooted bipartition scorer matching `../score.py` semantics (`preserve_underscores=True`, binary split check).

### 3.1 Mathematical & Edge-Case Verification
- **Yang (1994) discrete Gamma (`+G4`)**: Verified against `scipy.stats.gamma` across $\alpha \in \{0.05, 0.25, 0.5, 1.0, 2.5, 10.0, 50.0\}$ to $\le 10^{-8}$.
- **Exact Felsenstein likelihood parity**:
  - `../dev/mini` (60 DNA, 800 cols): `naive = -39701.1429419836`; `3view64`, `comp64`, `spec64` all match with `diff = 0.0000000000`; `3view32` diff = `1.2e-4` ($3 \times 10^{-9}$ relative).
  - `prot_200_80gap` (200 AA, 4,000 cols, 80% gap): `3view64 = -209168.8628580623`; `comp64` diff = `2e-10`; `spec64` and `preproj` diff = `0.0000000000`; `3view32` diff = `4.3e-3` ($2 \times 10^{-8}$ relative).
  - Analytic spectral derivatives `d1`, `d2` match central finite differences on both DNA and 80%-gap Protein.
- **Mode A $O(\text{path})$ SPR invalidation (`test_path_inval`)**: 30 random SPR moves on `prot_200_80gap` matched fresh `invalidate_all()` with `max_err = 7.28e-12`.
- **Edge-case suite (`test_edge_cases.py`)**: All 7 cases passed (`duplicates_dna`, `all_identical`, `gaps_iupac_rna`, `protein_ambig`, `tiny_3`, `tiny_2`, `tiny_4_t1`), all returning exact taxon sets and valid Newick trees.
- **Single-thread check**: `../dev/mini` at `threads=1` completed in `3.06s`, `32.8 MB` RAM, `LL = -39416.49`, `RF = 14`, `1 - nRF = 0.8772`, `estimated_is_binary = True`.

### 3.2 Final Measured Results (8 CPU Threads)

| Dataset | Regime (Taxa $\times$ Cols, Gap) | Mode / CLV | Wall Time | Peak RAM | Final ML LL | RF | `1 - nRF` | Binary |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `../dev/mini` (supplied dev set) | 60 DNA $\times$ 800 (0.0%, deep) | 3view / f64 | **2.60s** | 93 MB | -39,417.04 | 12 | **0.8947** | Yes |
| `dna_200_deep` (sim) | 200 DNA $\times$ 500 (10.0%, deep) | 3view / f64 | **12.28s** | 171 MB | -59,254.39 | 110 | **0.7208** | Yes |
| `dna_1000` (sim) | 1,000 DNA $\times$ 1,000 (20.1%) | 3view / f64 | **27.35s** | 1.57 GB | -520,170.62 | 368 | **0.8154** | Yes |
| `dna_1250_short_deep` (sim) | 1,250 DNA $\times$ 400 (9.9%, deep, $\alpha=0.45$) | 3view / f64 | **16.25s** | 786 MB | -301,712.61 | 746 | **0.7009** | Yes |
| `dna_10000` (sim) | 10,000 DNA $\times$ 1,000 (20.0%) | 3view / f64 | **2m 11.25s** | 4.32 GB | -4,321,793.92 | 3,114 | **0.8443** | Yes |
| `prot_200_80gap` (sim) | 200 AA $\times$ 4,000 (80.0%, 20 genes) | 3view / f32 | **50.37s** | 2.87 GB | -208,707.69 | 120 | **0.6954** | Yes |
| `prot_300_lgf` (sim) | 300 AA $\times$ 1,500 (20.1%, shifted AA freqs -> `+F`) | 3view / f32 | **18.25s** | 1.65 GB | -333,570.50 | 42 | **0.9293** | Yes |
| `prot_1250` (sim) | 1,250 AA $\times$ 1,000 (30.0%, $\alpha=0.50$) | 3view / f32 | **26.05s** | 1.34 GB | -857,648.11 | 332 | **0.8669** | Yes |
| `prot_600_super` (sim) | 600 AA $\times$ 15,000 (79.8%, 50 genes) | 3view / f32 | **3m 04.77s** | 9.56 GB | -2,085,082.90 | 132 | **0.8894** | Yes |
| `prot_500_41k` (sim) | 500 AA $\times$ 41,000 (80.1%, 100 genes, rate SD 0.4 -> `+I`) | compact / f32 | **3m 50.26s** | 6.88 GB | -4,430,948.23 | 80 | **0.9195** | Yes |
| `prot_10000` (sim) | 10,000 AA $\times$ 400 (30.0%, $\alpha=0.55$) | 3view / f32 | **3m 02.76s** | 4.08 GB | -2,567,222.92 | 4,620 | **0.7689** | Yes |

### 3.3 Estimated Tree vs. True Tree Optimized ML Log-Likelihood
On every dataset checked with `compare_true_ll` / `check_prot_ll` / `check_10k_ll`, SylvaML achieved a strictly higher ML log-likelihood than the generating true topology under the fitted substitution model:
- `../dev/mini`: estimated `-39,417.04` vs. true `-39,423.58` (`+6.5` LL)
- `dna_1250_short_deep`: estimated `-301,712.61` vs. true `-302,010.63` (`+298.0` LL)
- `prot_1250`: estimated `-857,643.74` vs. true `-857,750.41` (`+106.7` LL)
- `prot_500_41k`: estimated `-4,430,948.23` vs. true `-4,431,800.75` (`+852.5` LL)
- `dna_10000`: estimated `-4,321,793.92` vs. true `-4,323,417.78` (`+1,623.9` LL)
- `prot_10000`: estimated `-2,567,222.92` vs. true `-2,568,587.80` (`+1,364.9` LL)

---

## 4. Measured Tradeoffs & Known Limitations

- **Rate model family**: SylvaML implements Yang (1994) 4-category discrete Gamma (`+G4`) with automatic BIC `+I` (invariable sites) and `+F` (empirical protein frequencies), matching standard `GTR+G4` and `LG+G4` models. It does not currently fit FreeRate (`+R`) mixtures or partitioned per-gene models; on strongly rate-heterogeneous multi-gene supermatrices (`prot_500_41k`), automatic `+I+G4` captured `+5,547` LL over `+G4` and achieved `1 - nRF = 0.9195`, though multi-gene partition models could further reduce topological error when gene rates are strongly multimodal.
- **Mixed-precision CLVs on large Protein alignments**: Using `float` (`f32`) CLVs with `double` (`f64`) spectral NR and LL accumulation cuts RAM by 2x and doubles AVX2 throughput on 20-state protein alignments (`N * P >= 80,000`), introducing $< 3 \times 10^{-8}$ relative log-likelihood difference. On ultra-long alignments with tiny branch-length likelihood differences (`< 1e-3`), `f32` CLV noise is small relative to our `eps >= 5e-3` SPR acceptance threshold.
- **Mode B vs. Mode A threshold**: Mode B (`full_3view`) uses up to 12 GiB of CLV memory for maximum node/move-level parallel speed; datasets whose 3-view CLVs exceed 12 GiB fall back automatically to Mode A (`compact`, `site_omp=on`). On datasets with very large `N` and moderate `P` just above 12 GiB (e.g., 10,000 AA $\times$ 1,500 cols), Mode A reduces RAM 3x at the cost of higher OpenMP barrier overhead per Euler step compared to Mode B.
- **Stochastic perturbation budget**: Stage 4 Ratchet is gated to fast small/medium datasets (`N <= 1500`, `est_work <= 1.5e7`, elapsed `< 45s`) so large supermatrices and 10,000-taxon runs stay within a few minutes rather than spending hours on repeated perturbations; on huge alignments, escaping local optima relies instead on diverse starting trees, escalating radius ML-SPR, and multi-cycle Global Parsimony-Guided ML-SPR.
- **Architecture-specific compilation**: `build.sh` compiles with `-march=native` to exploit AVX2/FMA/POPCNT on the target host; all AVX2 paths have portable scalar C++20 fallbacks guarded by `#ifdef __AVX2__`.

---

## 5. Exact Commands Run

```bash
# 1. Build SylvaML offline
./treebuild/build.sh

# 2. Mathematical & edge-case verification
g++ -std=c++20 -O3 -march=native -fopenmp bench_tools/test_verify2.cpp -o bench_tools/test_verify2
g++ -std=c++20 -O3 -march=native -fopenmp bench_tools/test_path_inval.cpp -o bench_tools/test_path_inval
./bench_tools/test_verify2 ../dev/mini/msa.fasta ../dev/mini/true.nwk
./bench_tools/test_verify2 bench_data/prot_200_80gap/msa.fasta bench_data/prot_200_80gap/true.nwk
./bench_tools/test_path_inval bench_data/prot_200_80gap/msa.fasta bench_data/prot_200_80gap/true.nwk
python3 bench_tools/test_edge_cases.py

# 3. Synthetic benchmark generation (outside treebuild/)
python3 bench_tools/sim_bench.py --out bench_data/dna_200_deep --taxa 200 --sites 500 --alphabet dna --alpha 0.5 --mean-internal 0.08 --mean-tip 0.45 --gap 0.10 --genes 1 --seed 101
python3 bench_tools/sim_bench.py --out bench_data/dna_1000 --taxa 1000 --sites 1000 --alphabet dna --alpha 0.6 --mean-internal 0.06 --mean-tip 0.30 --gap 0.20 --genes 1 --seed 102
python3 bench_tools/sim_bench.py --out bench_data/prot_200_80gap --taxa 200 --sites 4000 --alphabet aa --alpha 0.6 --mean-internal 0.06 --mean-tip 0.30 --gap 0.80 --genes 20 --seed 103
python3 bench_tools/sim_bench.py --out bench_data/prot_600_super --taxa 600 --sites 15000 --alphabet aa --alpha 0.6 --mean-internal 0.05 --mean-tip 0.25 --gap 0.80 --genes 50 --seed 201
python3 bench_tools/sim_bench.py --out bench_data/dna_10000 --taxa 10000 --sites 1000 --alphabet dna --alpha 0.6 --mean-internal 0.05 --mean-tip 0.25 --gap 0.20 --genes 1 --seed 202
python3 bench_tools/sim_bench.py --out bench_data/prot_500_41k --taxa 500 --sites 41000 --alphabet aa --alpha 0.6 --mean-internal 0.05 --mean-tip 0.25 --gap 0.80 --genes 100 --gene-rate-sd 0.4 --seed 301
python3 bench_tools/sim_bench.py --out bench_data/prot_1250 --taxa 1250 --sites 1000 --alphabet aa --alpha 0.5 --mean-internal 0.06 --mean-tip 0.35 --gap 0.30 --genes 1 --seed 302
python3 bench_tools/sim_bench.py --out bench_data/dna_1250_short_deep --taxa 1250 --sites 400 --alphabet dna --alpha 0.45 --mean-internal 0.08 --mean-tip 0.45 --gap 0.10 --genes 1 --seed 303
python3 bench_tools/sim_bench.py --out bench_data/prot_300_lgf --taxa 300 --sites 1500 --alphabet aa --alpha 0.55 --mean-internal 0.06 --mean-tip 0.30 --gap 0.20 --genes 1 --shifted-freqs --seed 304
python3 bench_tools/sim_bench.py --out bench_data/prot_10000 --taxa 10000 --sites 400 --alphabet aa --alpha 0.55 --mean-internal 0.05 --mean-tip 0.25 --gap 0.30 --genes 1 --seed 401

# 4. Timed benchmark & RF self-scoring runs (8 threads; plus 1-thread check on ../dev/mini)
/usr/bin/time -v ./treebuild/run.sh ../dev/mini/msa.fasta out_v7_mini.nwk 8
python3 bench_tools/rf_score.py ../dev/mini/true.nwk out_v7_mini.nwk
/usr/bin/time -v ./treebuild/run.sh ../dev/mini/msa.fasta out_v7_mini_t1.nwk 1
python3 bench_tools/rf_score.py ../dev/mini/true.nwk out_v7_mini_t1.nwk
for ds in dna_200_deep dna_1000 dna_1250_short_deep dna_10000 prot_200_80gap prot_300_lgf prot_1250 prot_600_super prot_500_41k prot_10000; do
    /usr/bin/time -v ./treebuild/run.sh bench_data/$ds/msa.fasta out_v7_${ds}.nwk 8
    python3 bench_tools/rf_score.py bench_data/$ds/true.nwk out_v7_${ds}.nwk
done

# 5. Clean-handoff & fresh-copy offline build/run simulation
rm -rf treebuild/bin
MSA_ABS="$(realpath ../dev/mini/msa.fasta)"
cp -a treebuild /tmp/sylvaml_fresh_verify
(cd /tmp/sylvaml_fresh_verify && ./build.sh && ./run.sh "$MSA_ABS" /tmp/sylvaml_fresh_out.nwk 8)
python3 bench_tools/rf_score.py ../dev/mini/true.nwk /tmp/sylvaml_fresh_out.nwk
rm -rf /tmp/sylvaml_fresh_verify /tmp/sylvaml_fresh_out.nwk
```
