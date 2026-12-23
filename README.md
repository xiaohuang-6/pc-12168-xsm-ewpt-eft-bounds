# PC-012168: Nonperturbative Parameters for Electroweak Transitions Predicted to be Visible to LISA

This repository presents a **partial result** toward [`PC-012168`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-012168) (*Nonperturbative parameters for electroweak transitions predicted to be visible to LISA*). The open problem itself remains **open**: we do not compute a continuum-extrapolated nonperturbative nucleation rate with dynamical $SU(2)_L \times U(1)_Y$ gauge fields and real-time prefactor for a LISA-visible xSM benchmark.

## Contents

- [`proof.md`](proof.md) — Self-contained derivations and proofs of **Theorems 1–4**, exact primary-source attributions (`arXiv:2405.01191`, `hep-lat/9504001`, `arXiv:2103.07467`), a **Reproduced vs. New Results** table, complete audit of all 16 bundled `solve.cpp` simulation shards, fixed-solver benchmark results (`solve_fixed.cpp`), verified literature regime map (16 primary sources), and honest caveats.
- [`solve.cpp`](solve.cpp) — Original scrubbed C++20+OpenMP source from the 16-shard sweep (kept unmodified for audit reproducibility; single-line environment-variable hygiene scrub on line 873 replacing a scheduler-specific variable name with generic `ARRAY_TASK_ID`).
- [`solve_fixed.cpp`](solve_fixed.cpp) — Revision-1 fixed C++20+OpenMP 3D $O(4)\times\mathbb{Z}_2$ solver correcting the 2-loop sunset sign and missing $\zeta = 0.08849$, line-529 `cur_p2` detailed balance, UV-subtracted order-parameter normalization, Umbrella+WHAM+Berg MUCA tunneling with frozen production weights, exact 5-term Clausius–Clapeyron latent heat (fixing both omitted quartic $d\lambda/dT$ terms and the `1/T_c^3` dimensional bug), and strict `T_c` bracketing (no silent fallback).
- [`data/`](data/) — Lossless deterministic `gzip -9 -n` (`mtime=0`, `FNAME=0`) archive of all 16 original raw simulation shards (`results_0.json.gz`–`results_15.json.gz`, `26,697` B raw → `11,564` B compressed) plus [`data/manifest.json`](data/manifest.json) with SHA-256 digests.
- [`data_fixed/benchmark_results.json`](data_fixed/benchmark_results.json) — Deterministic fixed-seed output from `solve_fixed.cpp` on the nucleating two-step benchmark ($\lambda_{hs}=0.45, \lambda_s=0.50, T_c^{\text{tree}}=115\text{ GeV}$) across `8^2x16`, `10^2x20`, `12^2x24`, `16^2x32` (`aT=1/3`), `12^2x24` (`aT=1/4`), and two controlled single-bug ablations.
- [`candidate.json`](candidate.json) — Machine-readable summary of theorems, exact attributions, 80-digit `arb` brackets, 16-shard audit metrics, fixed-solver benchmark metrics, bug inventory, and verified references.
- [`verify.py`](verify.py) / [`verify.sh`](verify.sh) — Standalone deterministic Python-only verifier (`numpy`, `scipy`, `sympy`, 80-dps `python-flint` `arb`, zero network calls, zero C++ build required): verifies archive SHA-256s, Theorems 1–4, `solve_fixed.cpp` & `data_fixed/benchmark_results.json` (incl. independent 5-term Clausius–Clapeyron reconstruction), runs **16** fail-closed tamper tests, and enforces privacy/hygiene checks across all files (skipping `.git/` and `trace/`, incl. decompressed `.json.gz`).
- [`check_output.txt`](check_output.txt) — Exact byte-identical stdout of `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`.
- [`log.md`](log.md) — Concise chronological research and verification log.

## Headline Results

1. **Theorem 1 (Exact 3D $\overline{\text{MS}}$-to-Lattice Matching & Two-Loop Sign Error):** Exact $d=3$ power counting ($\omega = 3 - E/2 - V$), `sympy` Wick-contraction derivation of $c_{2,h} = 12\lambda_{h,3}^2 + 2\lambda_{hs,3}^2$ and $c_{2,s} = 6\lambda_{s,3}^2 + 8\lambda_{hs,3}^2$, exact 2-loop RG invariance of $V_3^{(2)}$ on both axes, Hessian saddle-point exclusion of interior minima for $\lambda_{hs} > \sqrt{\lambda_h\lambda_s} \in [0.254041, 0.254042]$, and exact parallel-phase coupling $\lambda_{hs}^* \in [3.896565, 3.896566]$. Proves `solve.cpp` negates the 2-loop sunset counterterm (and omits $\zeta = 0.08849(1)$), leaving a UV-divergent mass residual reaching `[-0.244430, -0.244429]` (`-18.83%`) for Higgs and `[-1.009897, -1.009896]` (`-47.57%`) for singlet at task 15 ($\lambda_{hs} = 1.60$, $aT = 1/6$).
2. **Theorem 2 (Perturbative & High-$T$ DR Accuracy at Sizable $\lambda_{hs}$):** Exact closed-form 3D 2-loop $\overline{\text{MS}}$ evaluation shows 1-loop overpredicts $L/T_c^4$ by `+18.8%` (`0.65`) → `+32.0%` (`0.90`) → `+58.2%` (`1.20`) → **`+117.6%`** (`1.60`) and shifts $T_c$ by `-2.8%` → **`-14.6%`**, while 2-loop $\mu_3 \in [0.5T, 2T]$ scale variation remains `0.75%–1.39%`. Exact high-$T$ $J_B(y^2)$ series has convergence radius $|y| = 2\pi$ with Leibniz two-sided bounds certified via 80-dps `arb` + `acb.integral`: at $y = 3.75$ (matching $m_s(\phi_c, 0)/T_c \approx 3.751$ at $\lambda_{hs}=1.60$), omitting dim-6 incurs **`[43.42, 43.43]%`** error in $J_B(y^2) - J_B(0)$ (reduced to `[-4.76, -4.75]%` with dim-6), and omitted 1-loop quartic matching shifts $\lambda_h$ by `+21.9%` at $\mu_4 = \pi T$ to `-15.6%` at $\mu_4 = 4\pi T$.
3. **Theorem 3 (Thermodynamic Conventions & GW Error Amplification):** Exact Clausius–Clapeyron latent heat identity (identifying omitted quartic $\frac{d\lambda_{i,3}}{dT}$ terms), convention ratio $\alpha_{\text{code}}/\alpha_\theta = 4/3$, exact thin-wall sensitivities ($\partial\ln\eta_n/\partial\ln\sigma = 3/2$), showing a *first-order linearized* `10%` shift in $\sigma/T_c^3$ shifts $\Gamma$ by $e^{0.30\times 140} \in [1.739, 1.740]\times 10^{18}$ at fixed $T$ ($S_* = 140$; exact nonlinear `10%` shift gives $e^{46.34} \approx 1.334\times 10^{20}$, `15.37%` in $\eta_n$), and the `1L`-vs-`2L` $\alpha_\theta$ error at $\lambda_{hs} = 1.60$ induces `[4.73, 4.74]x` error in $\alpha^2$ scaling (`[20.15, 20.16]x` in the ultra-relativistic detonation fit $\kappa_D$).
4. **Theorem 4 (Exact Detailed-Balance Defect & 16-Shard Audit):** Exact deterministic finite-grid transition-matrix proof shows `solve.cpp` line 529 (`new_p2` instead of `cur_p2` on rejected Higgs proposals) violates stationarity (`6.5922e-03`, bias `<s^2> = -10.06%`, `<phi^2> = +3.58%`; fixed kernel gives `2.78e-17`). Across all 16 shards (`max_param_err = 4.50e-10`, `max_pert_err = 6.32e-09`): `16/16` have `total_round_trips = 0`, `11/16` fall back to `T_sim` (`T_c_err = 5.503840e-14` pure ULP noise on task 2), `5/16` have `barrier_log = 0` and inverted `dOs_over_V > 0`, `16/16` fail to nucleate perturbatively (`min S3/T = 740.5–8628.0 >> 140`), task 3's expected Higgs order parameter `M_H = 1.636` exceeds `muca.m_max = 1.6`, and line 756 divides by `T_c^3` instead of `T_c^2`.
5. **Fixed Solver & Controlled Nucleating Benchmark (`solve_fixed.cpp`):** On $\lambda_{hs}=0.45, \lambda_s=0.50, T_c^{\text{tree}}=115\text{ GeV}$ ($\min S_3/T|_{\text{1L}}=112.5 < 140$), the fixed solver achieves `39` full round trips across `8^2x16–12^2x24` (`rt = 12, 10, 7, 10`), zero clamping on `L >= 10`, exact 5-term Clausius–Clapeyron agreement (`max |L - L_fd| = 2.57e-07`), monotonic finite-volume convergence $T_c(L): 129.19 \to 125.68 \to 122.79 \to 119.06 \to 115.36\text{ GeV}$ toward $T_c^{\text{2L}} = 112.02\text{ GeV}$, and `16^2x32` latent heat $L/T_c^4 = 0.5455 \pm 0.0159$ matching 2L (`0.5516`, `-0.39σ`) while excluding 1L (`0.6483`, `-6.47σ`; `rt = 0` on `16^2x32` noted candidly). Both single-bug ablations fail bracketing (`br=0`).

*(Explicit attributions: Theorem 1's pure-scalar mass matching reproduces `arXiv:2405.01191` Eqs. (25)–(26), (29) alongside `hep-lat/9504001` preprint Eqs. (24)–(25), (32), (34)–(35), (69); Theorem 2's quartic DR matching, dim-6 terms, and 1L-vs-2L breakdown map onto `arXiv:2103.07467` Eqs. (33), (35), (37), (46)–(47) and Table 2. See the full Reproduced vs. New Results table in `proof.md` §7.)*

## Reproduction

Requires Python 3 with `numpy`, `scipy`, `sympy`, and `python-flint`. Run:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh | diff -u check_output.txt -
```

Expected: exit code `0`, empty diff, runtime ~`42 s`.

To optionally re-compile and re-run `solve_fixed.cpp` (`g++ >= 11` with OpenMP; ~`2 min` on 8 threads):

```sh
g++ -O3 -std=c++20 -fopenmp solve_fixed.cpp -o /tmp/solve_fixed
OMP_NUM_THREADS=8 /tmp/solve_fixed --out /tmp/benchmark_results.json
diff -u data_fixed/benchmark_results.json /tmp/benchmark_results.json
```

## License

Text and data: CC BY 4.0. Code (`verify.py`, `verify.sh`, `solve.cpp`, `solve_fixed.cpp`): Apache-2.0.
