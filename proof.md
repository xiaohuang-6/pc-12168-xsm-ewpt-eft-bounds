# Nonperturbative Parameters for Electroweak Transitions Predicted to be Visible to LISA — Partial Result

**Problem:** [`PC-012168`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-012168) (*research_frontier*, `cosmology` / `inflation-and-the-early-universe`, posed from Caprini et al., *JCAP* **03** (2020) 024, [`arXiv:1910.13125`](https://arxiv.org/abs/1910.13125)).

**Claim status:** **Partial result.** `PC-012168` remains **open**.

---

## 1. Scope and Honest Framing

`PC-012168` asks for nonperturbative determinations of the nucleation temperature $T_n$, transition strength $\alpha$, and inverse duration $\beta/H_*$ for electroweak first-order phase-transition benchmarks predicted to be visible to LISA, together with:

1. *"How accurate are the perturbative inputs for benchmarks requiring sizable scalar couplings?"*
2. *"If the plasma is matched to a three-dimensional theory by integrating out short-distance thermal modes, quantify the accuracy of that matching as well as the infrared lattice calculation where relevant."*

This contribution **does not** deliver a full nonperturbative gauge-plus-scalar-plus-singlet lattice determination of $(T_n, \alpha, \beta/H_*)$ or a real-time dynamical nucleation prefactor for a LISA-visible benchmark. Instead, it provides four verified analytical/forensic results **plus** a fully fixed scalar-sector solver (`solve_fixed.cpp`) and a controlled, deterministic, genuinely nucleating multi-volume 3D $O(4) \times \mathbb{Z}_2$ lattice benchmark (`data_fixed/benchmark_results.json`), with explicit primary-source attribution separating reproduced literature relations from new results (§7):

- **Theorem 1** reproduces the super-renormalizable 3D $\overline{\text{MS}}$-to-lattice mass matching in the pure-scalar limit of Niemi, Ramsey-Musolf, and Xia (`arXiv:2405.01191`, Eqs. (25)–(26) and (29)) and Laine (`hep-lat/9504001`, preprint Eqs. (24)–(25), (32), (34)–(35), and (69)), verifies two-loop RG invariance and coexistence-manifold geometry in `sympy`/`arb`, and proves that `solve.cpp` contains a UV-divergent **sign error** in its two-loop sunset counterterm (plus omitted $\zeta = 0.08849(1)$).
- **Theorem 2** maps its one-loop quartic DR matching and dimension-6 coefficients directly onto Niemi, Schicho, and Tenkanen (`arXiv:2103.07467`, Eqs. (33), (35), (37), (46)–(47)), evaluates the 1-loop vs 2-loop two-step breakdown on the ungauged `solve.cpp` benchmark sequence (paralleling the full-xSM breakdown in `arXiv:2103.07467` Table 2), and adds **new** rigorous 80-digit `arb` + `acb.integral` Leibniz two-sided remainder bounds on $J_B(y^2)$ with convergence radius $|y| = 2\pi$.
- **Theorem 3** proves exact Clausius–Clapeyron latent-heat (cf. `arXiv:2405.01191` Eq. (19)) and $\alpha$-convention identities (identifying both the omitted quartic $d\lambda_{i,3}/dT$ terms **and** a $1/T_c^3$-vs-$1/T_c^2$ dimensional bug on `solve.cpp` line 756) and derives exact logarithmic error-amplification laws into $(T_n, \beta/H_*, \Gamma, \Omega_{\text{sw}} h^2)$.
- **Theorem 4** proves an exact detailed-balance violation on `solve.cpp` line 529 (`new_p2` instead of `cur_p2` when a Higgs proposal is rejected) via a deterministic 16-state Markov transition matrix, and audits **all 16 bundled raw simulation shards** (`data/results_0.json.gz`–`data/results_15.json.gz`, lossless deterministic `gzip -9 -n`).
- **Fixed Solver & Controlled Nucleating Benchmark (`solve_fixed.cpp`, §6.5)** keeps original `solve.cpp` untouched for audit reproducibility, fixes all numerical/algorithmic bugs in `solve_fixed.cpp`, and runs a deterministic, genuinely nucleating two-step benchmark ($\lambda_{hs} = 0.45, \lambda_s = 0.50, T_c^{\text{tree}} = 115\text{ GeV}$, $\min S_3/T|_{\text{1L}} = 112.5 < 140$) across four volumes at $aT = 1/3$ ($8^2\!\times\!16$ through $16^2\!\times\!32$) plus $12^2\!\times\!24$ at $aT = 1/4$ and two controlled single-bug ablations.

All symbolic identities are verified in `sympy`, all outward-rounded numerical enclosures are certified with 80-digit `python-flint` `arb` ball arithmetic (including `acb.integral` with an analytic tail ball for $J_B(y^2)$), and every check — including independent 5-term Clausius–Clapeyron verification of `solve_fixed.cpp`'s benchmark output — is reproduced deterministically by `PYTHONDONTWRITEBYTECODE=1 sh verify.sh` with 16 fail-closed tamper tests and zero network calls.

---

## 2. Model Definition and Conventions

We analyze the $\mathbb{Z}_2$-symmetric two-step scalar sector studied in `solve.cpp`, mapped onto the 3D Euclidean scalar EFT for an $O(4)$ Higgs doublet $\Phi = (\phi_0, \phi_1, \phi_2, \phi_3)$ and real singlet $s$:

$$S_3[\Phi, s] = \int d^3 x \left[ \frac{1}{2}|\nabla\Phi|^2 + \frac{1}{2}(\nabla s)^2 + \frac{1}{2}m_{h,3}^2|\Phi|^2 + \frac{1}{4}\lambda_{h,3}|\Phi|^4 + \frac{1}{2}m_{s,3}^2 s^2 + \frac{1}{4}\lambda_{s,3} s^4 + \frac{1}{2}\lambda_{hs,3}|\Phi|^2 s^2 \right],$$

with $N_H = 4$, 4D inputs $v = 246.22\text{ GeV}$, $m_h = 125.1\text{ GeV}$, $\lambda_h = m_h^2/(2v^2) \approx 0.129074$, $\lambda_s = 0.50$, $g = 0.652$, $g' = 0.357$, $y_t = 0.993$, $g_* = 107.75$ (SM $+ 1$ real singlet), $\mu_h^2 = -m_h^2/2 = -7825.005\text{ GeV}^2$, and 1-loop high-$T$ thermal mass coefficients

$$c_h = \frac{3g^2 + g'^2}{16} + \frac{1}{4}y_t^2 + \frac{1}{2}\lambda_h + \frac{1}{12}\lambda_{hs}, \qquad c_s = \frac{1}{4}\lambda_s + \frac{1}{3}\lambda_{hs}.$$

*(Important physical omission: although $g, g', y_t$ enter $c_h$, `solve.cpp` drops the $SU(2)_L \times U(1)_Y$ gauge fields and temporal scalars $A_0, B_0$ entirely from $S_3$, so it studies a pure $O(4) \times \mathbb{Z}_2$ scalar EFT rather than the full gauged xSM; see §6 and §7.)*

The four benchmark portal couplings are $\lambda_{hs} \in \{0.65, 0.90, 1.20, 1.60\}$, each with $\mu_s^2$ fixed so that the tree-level coexistence temperature is $T_c^{\text{tree}} = 95\text{ GeV}$:

$$m_{s,3}^2(T_c^{\text{tree}}) = -\sqrt{\frac{\lambda_s}{\lambda_h}}\big(-m_{h,3}^2(T_c^{\text{tree}})\big) < 0, \qquad m_{h,3}^2(T) = \mu_h^2 + c_h T^2, \qquad m_{s,3}^2(T) = \mu_s^2 + c_s T^2.$$

On a 3D simple-cubic lattice of spacing $a$ and dimensionless fields $\hat\Phi = a^{1/2}\Phi$, $\hat s = a^{1/2}s$, the bare lattice action is

$$S_{\text{lat}} = \sum_x \left[ \frac{1}{2}\sum_{\mu=1}^3 \big(|\hat\Phi_{x+\hat\mu} - \hat\Phi_x|^2 + (\hat s_{x+\hat\mu} - \hat s_x)^2\big) + \frac{1}{2}\hat m_h^2|\hat\Phi_x|^2 + \frac{1}{4}\hat\lambda_h|\hat\Phi_x|^4 + \frac{1}{2}\hat m_s^2\hat s_x^2 + \frac{1}{4}\hat\lambda_s\hat s_x^4 + \frac{1}{2}\hat\lambda_{hs}|\hat\Phi_x|^2\hat s_x^2 \right],$$

with $\hat\lambda_i = a\lambda_{i,3}$ and $\hat m_i^2 = a^2 m_{i,0}^2$. Four lattice geometries/spacings $(L_x = L_y, L_z, aT) \in \{(16,32,1/3), (20,40,1/4), (24,48,1/5), (32,64,1/6)\}$ define the 16 tasks (`task_id = 4*b + g`).

---

## 3. Theorem 1 — Exact Super-Renormalizable 3D $\overline{\text{MS}}$-to-Lattice Matching, Two-Loop RG Invariance, and Coexistence Geometry

**Theorem 1.** For the 3D Euclidean $O(N_H) \times \mathbb{Z}_2$ scalar EFT ($N_H = 4$) with quartic interaction tensor $g_{abcd} = \partial^4 V / (\partial\varphi_a \partial\varphi_b \partial\varphi_c \partial\varphi_d)$ on $\varphi = (\phi_0, \phi_1, \phi_2, \phi_3, s)$:

1. **(All-orders super-renormalizability)** A connected 1PI diagram with $E$ external legs, $V$ quartic vertices, $I = (4V - E)/2$ internal propagators, and $L = I - V + 1$ loops has superficial degree of UV divergence in $d = 3$:
   $$\omega = 3L - 2I = 3 - \frac{E}{2} - V.$$
   Consequently:
   - For $E = 2$ (self-energy): $V = 1$ ($\omega = 1$, linear divergence), $V = 2$ ($\omega = 0$, logarithmic divergence), and **all** $V \ge 3$ ($\ge 3$-loop) diagrams have $\omega \le -1$ (UV finite, vanishing as $\mathcal{O}(a^{V-2})$).
   - For $E = 4$ (quartic couplings): $V = 1$ is tree-level, and **all** $V \ge 2$ loops have $\omega \le -1$ (UV finite, so $\beta_{\lambda_{i,3}} = 0$ identically in 3D $\overline{\text{MS}}$).
   - For $E = 0$ (vacuum energy): field-independent UV divergences occur up to $V = 3$ (4-loop), which cancel out of all phase differences $\Delta V_3$.

2. **(Exact 1-loop and 2-loop $\overline{\text{MS}}$-to-lattice mass matching)** Expanding $S_{\text{eff}} = S_0 + \langle S_{\text{int}}\rangle - \frac{1}{2}\langle S_{\text{int}}^2\rangle_c$ yields the 1-loop tadpole coefficients $\delta m_i^2 = \frac{1}{2}\sum_k g_{iikk} I(m_k)$ and 2-loop sunset coefficients $c_{2,i} = \frac{1}{6}\sum_{j,k,l} g_{ijkl}^2$ (`sympy`-verified over all $5^4 = 625$ tensor entries):
   $$c_{1,hh} = (N_H + 2)\lambda_{h,3} = 6\lambda_{h,3}, \quad c_{1,hs} = \lambda_{hs,3}, \qquad c_{1,sh} = N_H\lambda_{hs,3} = 4\lambda_{hs,3}, \quad c_{1,ss} = 3\lambda_{s,3},$$
   $$c_{2,h} = 2(N_H + 2)\lambda_{h,3}^2 + 2\lambda_{hs,3}^2 = 12\lambda_{h,3}^2 + 2\lambda_{hs,3}^2, \qquad c_{2,s} = 6\lambda_{s,3}^2 + 2N_H\lambda_{hs,3}^2 = 6\lambda_{s,3}^2 + 8\lambda_{hs,3}^2.$$
   Using the 3D $\overline{\text{MS}}$ and simple-cubic lattice integrals (Laine 1995 [`hep-lat/9504001`, preprint Eq. (24) `sigma`, Eq. (25) `d31`, Eq. (32) `i1`, Eq. (34) `Ia`, Eq. (35) `i2`, and Eq. (69) `d32`]; Farakos et al. 1995 [`hep-lat/9412091`]) and Niemi, Ramsey-Musolf, and Xia ([`arXiv:2405.01191`](https://arxiv.org/abs/2405.01191), Eqs. (25)–(26) and (29)),
   $$I_{\text{lat}}(m) - I_{\overline{\text{MS}}}(m) = \frac{\Sigma}{4\pi a} + \mathcal{O}(a), \qquad H_{\text{lat}}(m_1, m_2, m_3) - H_{\overline{\text{MS}}}(m_1, m_2, m_3) = \frac{1}{16\pi^2}\left(\ln\frac{6}{a\mu_3} + \zeta\right) + \mathcal{O}(a),$$
   with Watson constant $\Sigma = 3.175911535625$ and 2-loop sunset constant $\zeta = 0.08849(1)$ (`arXiv:2405.01191` Eq. (29)), the **exact** bare lattice masses reproducing continuum 3D $\overline{\text{MS}}$ parameters at scale $\mu_3$ up to $\mathcal{O}(a)$ are (reproducing the $\bar g = \bar g' = 0$ scalar limit of `arXiv:2405.01191` Eqs. (25)–(26)):
   $$m_{h,0}^2 = m_{h,3}^2(\mu_3) - \frac{\Sigma}{4\pi a}\big(6\lambda_{h,3} + \lambda_{hs,3}\big) + \frac{12\lambda_{h,3}^2 + 2\lambda_{hs,3}^2}{16\pi^2}\left(\ln\frac{6}{a\mu_3} + \zeta\right),$$
   $$m_{s,0}^2 = m_{s,3}^2(\mu_3) - \frac{\Sigma}{4\pi a}\big(3\lambda_{s,3} + 4\lambda_{hs,3}\big) + \frac{6\lambda_{s,3}^2 + 8\lambda_{hs,3}^2}{16\pi^2}\left(\ln\frac{6}{a\mu_3} + \zeta\right).$$
   **Explicit normalization map to `arXiv:2405.01191` Eq. (1) and `arXiv:2103.07467`:** Both references write $V(\phi, S) = m_\phi^2\phi^\dagger\phi + \lambda(\phi^\dagger\phi)^2 + \frac{1}{2}m_S^2 S^2 + \frac{1}{4}b_4 S^4 + \frac{1}{2}a_2 S^2\phi^\dagger\phi$ (plus $\mathbb{Z}_2$-odd terms $b_1, b_3, a_1 = 0$ here) with $\phi^\dagger\phi = \frac{1}{2}|\Phi|^2$, giving the exact dictionary
   $$m_\phi^2 = m_h^2, \qquad m_S^2 = m_s^2, \qquad \lambda = \lambda_h, \qquad b_4 = \lambda_s, \qquad a_2 = 2\lambda_{hs}, \qquad T\bar\lambda = \lambda_{h,3}, \quad T\bar b_4 = \lambda_{s,3}, \quad T\bar a_2 = 2\lambda_{hs,3}.$$
   Substituting into `arXiv:2405.01191` Eq. (25) at $\bar g = \bar g' = 0$ gives $-\frac{\Sigma T}{8\pi a}(12\bar\lambda + \bar a_2) + \frac{T^2}{(4\pi)^2}(12\bar\lambda^2 + \frac{1}{2}\bar a_2^2)(\ln\frac{6}{a\bar\mu}+\zeta) = -\frac{\Sigma}{4\pi a}(6\lambda_{h,3}+\lambda_{hs,3}) + \frac{12\lambda_{h,3}^2+2\lambda_{hs,3}^2}{16\pi^2}(\ln\frac{6}{a\mu_3}+\zeta)$, and Eq. (26) gives $-\frac{\Sigma T}{4\pi a}(2\bar a_2 + 3\bar b_4) + \frac{T^2}{(4\pi)^2}(2\bar a_2^2 + 6\bar b_4^2)(\ln\frac{6}{a\bar\mu}+\zeta) = -\frac{\Sigma}{4\pi a}(4\lambda_{hs,3}+3\lambda_{s,3}) + \frac{8\lambda_{hs,3}^2+6\lambda_{s,3}^2}{16\pi^2}(\ln\frac{6}{a\mu_3}+\zeta)$ — matching our `sympy` Wick-contraction derivation identically. *(Note on `hep-lat/9504001` equation numbering: in the arXiv LaTeX preprint `9504001.tex`, `H_a - H_c` with $\ln\frac{6}{a\mu}+\zeta$ is Eq. (32) [`\label{i1}`], `I_a(m_T)^2 - I_c(m_T)^2` is Eq. (35) [`\label{i2}`], the 1-loop mass counterterm is Eq. (25) [`\label{d31}`], and the 2-loop $SU(2)+$Higgs mass counterterm $\delta m_L^2(\hbar^2)$ whose pure-scalar term is $+\frac{12\lambda_3^2}{16\pi^2}(\ln\frac{6}{a\mu}+\zeta)$ is Eq. (69) [`\label{d32}`]; all are cited explicitly to avoid ambiguity with the journal layout.)*
   The **positive** sign on the 2-loop sunset term is uniquely fixed by requiring $\mu_3$-independence of $m_{i,0}^2$:
   $$\mu_3 \frac{dm_{i,3}^2}{d\mu_3} = +\frac{c_{2,i}}{16\pi^2}, \qquad \mu_3 \frac{d}{d\mu_3}\big(V_0 + V_1 + V_2\big) = 0 \quad (\text{exact on both axes, } \text{up to } v\text{-independent constant}).$$
   *Proof of RG cancellation:* In 3D $\overline{\text{MS}}$, $I_{\overline{\text{MS}}}(m) = -\frac{m}{4\pi}$ is $\mu_3$-independent while $H_{\overline{\text{MS}}}(m_1, m_2, m_3) = \frac{1}{16\pi^2}\big(\ln\frac{\mu_3}{m_1+m_2+m_3} + \frac{1}{2}\big)$ satisfies $\mu_3 \partial_{\mu_3} H_{\overline{\text{MS}}} = +\frac{1}{16\pi^2}$. The 2-loop vacuum potential is $V_2 = \frac{1}{8}\sum_{a,b} g_{aabb} I_a I_b - \frac{1}{12}\sum_{a,b,c} (g^{(3)}_{abc})^2 H(m_a, m_b, m_c)$. On the Higgs axis $(\phi, 0)$ (resp. singlet axis $(0, s)$), the Hessian is strictly diagonal and $\partial_\phi[\frac{1}{2} c_{2,h}\phi^2 - \frac{1}{12}\sum (g^{(3)}_{abc})^2] = 0$ identically (verified symbolically in `verify.py`; Tamper Tests `T3`, `T4` confirm flipping the sign or multiplying by 2 breaks RG invariance immediately). $\square$

   *(Cross-check against published EQCD matching: the pure scalar $\lambda^2$ two-loop term in bare lattice mass carries the same positive sign $+(\ln\beta + 0.08849)$ with $\zeta = 0.08849(1)$.)*

3. **(Two-step coexistence geometry & parallel-phase coupling)** Set $u = |\Phi|^2 \ge 0$ and $v = s^2 \ge 0$. Then $V_0(u, v) = \frac{1}{2}(m_{h,3}^2 u + m_{s,3}^2 v) + \frac{1}{4}(\lambda_{h,3} u^2 + 2\lambda_{hs,3} uv + \lambda_{s,3} v^2)$ has constant Hessian $H_{uv} = \frac{1}{2}\begin{pmatrix}\lambda_{h,3} & \lambda_{hs,3}\\ \lambda_{hs,3} & \lambda_{s,3}\end{pmatrix}$ with $\det H_{uv} = \frac{1}{4}(\lambda_{h,3}\lambda_{s,3} - \lambda_{hs,3}^2)$. Whenever $\lambda_{hs} > \sqrt{\lambda_h\lambda_s} \in [0.254041, 0.254042]$ (here $\det H_{uv} = -0.0895, -0.1864, -0.3439, -0.6239$ for $\lambda_{hs} = 0.65, 0.90, 1.20, 1.60$), any interior stationary point $(u>0, v>0)$ is a strict saddle point, so global minima lie strictly on the coordinate axes. Moreover, the tree-level latent heat is proportional to $c_h/\sqrt{\lambda_h} - c_s/\sqrt{\lambda_s}$, which vanishes identically at the parallel-phase coupling
   $$\lambda_{hs}^* = \frac{c_h^{(0)}/\sqrt{\lambda_h} - c_s^{(0)}/\sqrt{\lambda_s}}{1/(3\sqrt{\lambda_s}) - 1/(12\sqrt{\lambda_h})} \in [3.896565, 3.896566],$$
   while $m_{h,3}^2(95\text{ GeV}) = 0$ occurs at $\lambda_{hs}^{(m_h=0)} \in [5.619778, 5.619779]$ (all certified at 80-dps `arb`).

### Corollary 1.1 — UV-Divergent Two-Loop Sunset Sign-Error Residuals in `solve.cpp`

`solve.cpp` lines 157–160 write `dm_h_log = -(...) * inv_16pi2 * log_term` and `dm_s_log = -(...) * inv_16pi2 * log_term`, **negating** the exact 2-loop sunset counterterm and omitting $\zeta = 0.08849(1)$. Thus the renormalized 3D mass parameters actually simulated at lattice spacing $a$ differ from the target $\overline{\text{MS}}$ parameters at $\mu_3 = T$ by the **logarithmically UV-divergent** residual

$$\Delta m_{i,3}^2(a) \equiv m_{i,0}^2(\text{code}) - m_{i,0}^2(\text{exact}) = -\frac{c_{2,i}}{16\pi^2}\left(2\ln\frac{6}{aT} + \zeta\right),$$

which diverges as $-\frac{c_{2,i}}{8\pi^2}\ln(1/a) \to -\infty$ as $a \to 0$. Outward-rounded 80-dps `arb` brackets across all 16 tasks (relative to $|m_{i,3}^2(T_{\text{sim}})|/T_{\text{sim}}^2$):

| Task | $\lambda_{hs}$ | $aT$ | $\Delta m_{h,3}^2/T^2$ (`arb` bracket) | % of $\|m_{h,3}^2\|$ | $\Delta m_{s,3}^2/T^2$ (`arb` bracket) | % of $\|m_{s,3}^2\|$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.65 | 1/3 | `[-0.038837, -0.038836]` | `[-6.84, -6.83]%` | `[-0.181377, -0.181376]` | `[-17.78, -17.77]%` |
| 1 | 0.65 | 1/4 | `[-0.042645, -0.042644]` | `[-7.52, -7.51]%` | `[-0.199158, -0.199157]` | `[-19.53, -19.52]%` |
| 2 | 0.65 | 1/5 | `[-0.045598, -0.045597]` | `[-8.04, -8.03]%` | `[-0.212949, -0.212948]` | `[-20.88, -20.87]%` |
| 3 | 0.65 | 1/6 | `[-0.048011, -0.048010]` | `[-8.46, -8.45]%` | `[-0.224218, -0.224217]` | `[-21.98, -21.97]%` |
| 4 | 0.90 | 1/3 | `[-0.067642, -0.067641]` | `[-10.53, -10.52]%` | `[-0.296596, -0.296595]` | `[-26.51, -26.50]%` |
| 5 | 0.90 | 1/4 | `[-0.074273, -0.074272]` | `[-11.56, -11.55]%` | `[-0.325671, -0.325670]` | `[-29.11, -29.10]%` |
| 6 | 0.90 | 1/5 | `[-0.079416, -0.079415]` | `[-12.36, -12.35]%` | `[-0.348224, -0.348223]` | `[-31.13, -31.12]%` |
| 7 | 0.90 | 1/6 | `[-0.083619, -0.083618]` | `[-13.02, -13.01]%` | `[-0.366651, -0.366650]` | `[-32.77, -32.76]%` |
| 8 | 1.20 | 1/3 | `[-0.114473, -0.114472]` | `[-14.07, -14.06]%` | `[-0.483919, -0.483918]` | `[-35.40, -35.39]%` |
| 9 | 1.20 | 1/4 | `[-0.125695, -0.125694]` | `[-15.45, -15.44]%` | `[-0.531358, -0.531357]` | `[-38.87, -38.86]%` |
| 10 | 1.20 | 1/5 | `[-0.134399, -0.134398]` | `[-16.52, -16.51]%` | `[-0.568155, -0.568154]` | `[-41.56, -41.55]%` |
| 11 | 1.20 | 1/6 | `[-0.141511, -0.141510]` | `[-17.39, -17.38]%` | `[-0.598220, -0.598219]` | `[-43.76, -43.75]%` |
| 12 | 1.60 | 1/3 | `[-0.197728, -0.197727]` | `[-15.24, -15.23]%` | `[-0.816939, -0.816938]` | `[-38.48, -38.47]%` |
| 13 | 1.60 | 1/4 | `[-0.217111, -0.217110]` | `[-16.73, -16.72]%` | `[-0.897024, -0.897023]` | `[-42.25, -42.24]%` |
| 14 | 1.60 | 1/5 | `[-0.232146, -0.232145]` | `[-17.89, -17.88]%` | `[-0.959143, -0.959142]` | `[-45.18, -45.17]%` |
| 15 | 1.60 | 1/6 | `[-0.244430, -0.244429]` | `[-18.83, -18.82]%` | `[-1.009897, -1.009896]` | `[-47.57, -47.56]%` |

*(Brackets above are evaluated at nominal $\zeta = 0.08849$; the published uncertainty $\pm 10^{-5}$ in $\zeta = 0.08849(1)$ shifts task 15's $\Delta m_{s,3}^2/T^2$ by $\pm 1.39 \times 10^{-6}$ and $\Delta m_{h,3}^2/T^2$ by $\pm 3.37 \times 10^{-7}$. The singlet shift is ~4× larger than the Higgs shift, systematically biasing the simulated bare theory toward the singlet vacuum — explaining in part why `analyze_subset` fails to cross equal weight on 11/16 shards.)*

---

## 4. Theorem 2 — Accuracy of Perturbation Theory and High-$T$ Dimensional Reduction at Sizable Portal Coupling

This section directly addresses `PC-012168`'s core open question for the $O(4) \times \mathbb{Z}_2$ two-step scalar EFT using exact closed-form 2-loop 3D $\overline{\text{MS}}$ calculations and exact 4D-to-3D high-$T$ matching bounds.

### Theorem 2A — Exact 4D-to-3D 1-Loop Hard-Scale Matching and Convergence Radius of High-$T$ DR

Integrating out the non-zero bosonic Matsubara modes $\omega_n = 2\pi n T$ ($n \in \mathbb{Z}\setminus\{0\}$) in the 4D scalar potential gives $V_{\text{hard}}(M^2) = \frac{1}{2}T\sum_{n\neq 0}\int\frac{d^3p}{(2\pi)^3}\ln(p^2 + \omega_n^2 + M^2)$, where $M$ is the background-dependent scalar mass matrix. Evaluating $I_k(\omega) = \int\frac{d^3p}{(2\pi)^3}(p^2+\omega^2)^{-k} = \frac{\Gamma(k-3/2)}{8\pi^{3/2}\Gamma(k)}\omega^{3-2k}$ (`sympy`-verified for $k=2,3,4$: $\frac{1}{8\pi\omega}$, $\frac{1}{32\pi\omega^3}$, $\frac{1}{64\pi\omega^5}$) yields:

1. **(Exact 1-loop scalar quartic matching — pure-scalar limit of `arXiv:2103.07467` Eqs. (33), (35), (37))** With $L_b = 2\ln\!\big(\mu_4 / (4\pi e^{-\gamma_E} T)\big)$, the 1-loop hard-mode shift is $\Delta\lambda_{i,3} = -\frac{c_{\lambda_i}}{16\pi^2} L_b T$ (`sympy`-verified from $\operatorname{tr}(M^4)$):
   $$c_{\lambda_h} = 12\lambda_h^2 + \lambda_{hs}^2, \qquad c_{\lambda_s} = 9\lambda_s^2 + 4\lambda_{hs}^2, \qquad c_{\lambda_{hs}} = \lambda_{hs}(6\lambda_h + 3\lambda_s + 4\lambda_{hs}).$$
   Under the dictionary $\lambda = \lambda_h$, $b_4 = \lambda_s$, $a_2 = 2\lambda_{hs}$ ($g = g' = y_t = 0$), these reproduce verbatim: `arXiv:2103.07467` Eq. (33) ($\lambda_3 = T\lambda + \frac{T}{(4\pi)^2}L_b(-12\lambda^2 - \frac{1}{4}a_2^2)$), Eq. (35) ($b_{4,3} = Tb_4 - \frac{T}{(4\pi)^2}L_b(a_2^2 + 9b_4^2)$), and Eq. (37) ($\lambda_{hs,3} = \frac{1}{2}a_{2,3} = T\lambda_{hs} + \frac{T}{(4\pi)^2}L_b(-6\lambda - 2a_2 - 3b_4)\lambda_{hs}$).
   At $\lambda_{hs} = 1.60$, `solve.cpp`'s tree-level matching ($\Delta\lambda_{i,3} = 0$) omits a shift in $\lambda_h$ of **`+21.9%`** at $\mu_4 = \pi T$ ($L_b = -1.6182$), `+3.1%` at $\mu_4 = 2\pi T$ ($L_b = -0.2319$, small only because $2\pi \approx 4\pi e^{-\gamma_E} \approx 7.0555$), and **`-15.6%`** at $\mu_4 = 4\pi T$ ($L_b = +1.1544$).

2. **(Exact dimension-6 / all-orders high-$T$ series & convergence radius $|y| = 2\pi$)** Converting $V_T = \frac{T^4}{2\pi^2} J_B(y^2)$ ($y = m/T$), the exact $k \ge 3$ Taylor term of the hard-mode expansion is:
   $$c_k y^{2k}, \qquad c_k = (-1)^{k-1}\frac{2\pi^{7/2}\,\Gamma(k - 3/2)\,\zeta(2k - 3)}{k!\,(4\pi^2)^k},$$
   giving $c_3 = +\frac{\zeta(3)}{384\pi^2}$ (dimension-6: $\Delta V_{\text{hard}, 6} = +\frac{\zeta(3)}{768\pi^4 T^2}\operatorname{tr} M^6$, with $\operatorname{tr} M^6|_{\text{Higgs},m=0} = (30\lambda_h^3 + \lambda_{hs}^3)\phi^6$ and $\operatorname{tr} M^6|_{\text{Singlet},m=0} = (27\lambda_s^3 + 4\lambda_{hs}^3)s^6$) and $c_4 = -\frac{\zeta(5)}{4096\pi^4}$ (dimension-8). Under $\phi^\dagger\phi = \frac{1}{2}|\Phi|^2$ and $a_2 = 2\lambda_{hs}, b_4 = \lambda_s$, these match the pure-scalar parts of `arXiv:2103.07467` **Eq. (46)** ($c_{6,0}(\phi^\dagger\phi)^3 = \frac{\zeta(3)}{(4\pi)^4}(80\lambda^3 + \frac{1}{3}a_2^3)\frac{|\Phi|^6}{8} = \frac{\zeta(3)}{768\pi^4}(30\lambda_h^3 + \lambda_{hs}^3)|\Phi|^6$) and **Eq. (47)** ($c_{0,6} S^6 = \frac{\zeta(3)}{(4\pi)^4}(\frac{1}{6}a_2^3 + 9b_4^3)s^6 = \frac{\zeta(3)}{768\pi^4}(4\lambda_{hs}^3 + 27\lambda_s^3)s^6$) identically. By the ratio test,
   $$\left|\frac{c_{k+1}}{c_k}\right| y^2 = \frac{k - 3/2}{k + 1}\cdot\frac{\zeta(2k-1)}{\zeta(2k-3)}\cdot\frac{y^2}{4\pi^2} \xrightarrow{k\to\infty} \frac{y^2}{4\pi^2},$$
   so the high-$T$ polynomial expansion converges **if and only if** $|y| \le 2\pi$ (radius of convergence strictly $y = 2\pi$, controlled by the first non-zero Matsubara branch point $y^2 = -(2\pi)^2$; $\Gamma(k-3/2)/k! \sim k^{-5/2}$ gives absolute convergence on the boundary $|y| = 2\pi$). Furthermore, since $c_k$ strictly alternates and $\frac{k-3/2}{k+1}\frac{\zeta(2k-1)}{\zeta(2k-3)} < 1$ for all $k \ge 3$, the **Leibniz alternating-series bound** yields exact, all-orders two-sided enclosures on the dim-4 remainder $R_4(y^2) = J_B(y^2) - J_B^{\text{ht4}}(y^2)$ and dim-6 remainder $R_6(y^2) = R_4(y^2) - c_3 y^6$ for all $0 \le y \le 2\pi$:
   $$0 \le R_4(y^2) \le \frac{\zeta(3)}{384\pi^2} y^6, \qquad -\frac{\zeta(5)}{4096\pi^4} y^8 \le R_6(y^2) \le 0.$$

   *Rigorous numerical verification:* Using 80-dps `acb.integral` on $[0, R]$ ($R = 45$) plus the elementary tail bound $0 \le -\int_R^\infty x^2\ln(1 - e^{-\sqrt{x^2+y^2}})\,dx \le 2(R^2 + 2R + 2)e^{-R}$ (since $-\ln(1-t) \le 2t$ for $0 < t \le 1/2$ and $\sqrt{x^2+y^2} \ge x$), `verify.py` certifies every inequality strictly in ball arithmetic:

| $y = m/T$ | $y / (2\pi)$ (`arb`) | $R_4 / \Delta J_B$ (`arb`) | Upper bound $c_3 y^6$ | $R_6 / \Delta J_B$ (`arb`) | Lower bound $-c_4 y^8$ |
|---:|---:|---:|---:|---:|---:|
| `0.50` | `[0.0795, 0.0796]` | `[0.00, 0.01]%` | `0.000005` | `[-0.01, 0.00]%` | `-0.000001` |
| `1.00` | `[0.1591, 0.1592]` | `[0.06, 0.07]%` | `0.000318` | `[-0.01, 0.00]%` | `-0.000003` |
| `1.50` | `[0.2387, 0.2388]` | `[0.43, 0.44]%` | `0.003613` | `[-0.01, 0.00]%` | `-0.000067` |
| `2.00` | `[0.3183, 0.3184]` | `[1.73, 1.74]%` | `0.020299` | `[-0.06, -0.05]%` | `-0.000666` |
| `2.50` | `[0.3978, 0.3979]` | `[5.27, 5.28]%` | `0.077435` | `[-0.27, -0.26]%` | `-0.003966` |
| `3.00` | `[0.4774, 0.4775]` | `[13.42, 13.43]%` | `0.231218` | `[-0.96, -0.95]%` | `-0.017052` |
| `3.75` | `[0.5968, 0.5969]` | **`[43.42, 43.43]%`** | `0.882027` | **`[-4.76, -4.75]%`** | `-0.101635` |
| `4.00` | `[0.6366, 0.6367]` | **`[61.31, 61.32]%`** | `1.299135` | **`[-7.59, -7.58]%`** | `-0.170322` |

At $\lambda_{hs} = 1.60$, the 2-loop singlet mass inside the Higgs phase reaches $m_s(\phi_c, 0)/T_c \approx 3.751$ ($y/(2\pi) \approx 0.597$), placing the heavy portal degree of freedom **squarely in the regime where dim-4 high-$T$ DR drops ~43% of the 1-loop thermal integral** $\Delta J_B(y^2)$ (and even adding dim-6 leaves a ~4.8% residual)! *(Caveat: $\Delta J_B(y^2)$ isolates the thermal function; in full 4D observables the zero-temperature Coleman–Weinberg log and tree-level potential partially dilute this percentage — as seen explicitly in the `-4.04%` shift on $L/T_c^4$ below — and in the full xSM, gauge/top modes and the 2-loop hard matching add further corrections.)*

### Quantitative 3D Tree vs One-Loop vs Two-Loop $\overline{\text{MS}}$ Benchmark Table

Solving the exact closed-form 3D 2-loop $\overline{\text{MS}}$ effective potential (figure-eight + sunset, Theorem 1) along both axes across $\lambda_{hs} \in \{0.30, 0.45, 0.65, 0.90, 1.20, 1.60\}$ reveals a dramatic divergence between 1-loop and 2-loop predictions at sizable portal coupling:

| $\lambda_{hs}$ | $T_c^{\text{tree}}$ | $T_c^{\text{1L}}$ | $T_c^{\text{2L}}$ | $\frac{T_c^{\text{1L}}-T_c^{\text{2L}}}{T_c^{\text{2L}}}$ | $L/T_c^4$ (tree) | $L/T_c^4$ (1L) | $L/T_c^4$ (2L) | $\frac{L^{\text{1L}}-L^{\text{2L}}}{L^{\text{2L}}}$ | $\alpha_\theta^{\text{2L}}$ | $\mu_3$ band ($0.5\text{–}2T$) | `2L+dim6` $\Delta L^\dagger$ | `2L+1Llam` $\Delta L$ | $m_s(\phi_c,0)/T_c$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.30` | `95.000` | `90.662` | `91.909` | `-1.36%` | `1.0627` | `1.4703` | `1.3448` | `+9.33%` | `0.00948` | `0.53%` | `-0.09%` | `-0.72%` | `0.566` |
| `0.45` | `95.000` | `89.655` | `91.312` | `-1.81%` | `0.9896` | `1.5446` | `1.3755` | `+12.29%` | `0.00970` | `0.57%` | `-0.11%` | `-0.81%` | `1.017` |
| `0.65` | `95.000` | `87.557` | `90.044` | **`-2.76%`** | `0.8961` | `1.7086` | `1.4377` | **`+18.84%`** | `0.01014` | `0.75%` | `-0.19%` | `-1.01%` | `1.459` |
| `0.90` | `95.000` | `83.724` | `87.798` | **`-4.64%`** | `0.7855` | `2.0658` | `1.5646` | **`+32.04%`** | `0.01103` | `1.00%` | `-0.45%` | `-1.46%` | `1.968` |
| `1.20` | `95.000` | `77.210` | `84.018` | **`-8.10%`** | `0.6620` | `2.8703` | `1.8145` | **`+58.18%`** | `0.01280` | `1.27%` | `-1.21%` | `-2.44%` | `2.627` |
| `1.60` | `95.000` | `65.385` | `76.536` | **`-14.57%`** | `0.5127` | `5.3438` | `2.4562` | **`+117.57%`** | `0.01732` | `1.39%` | **`-4.04%`** | **`-5.02%`** | `3.751` |

*($^\dagger$`2L+dim6` uses the $m=0$ quartic-induced piece $\operatorname{tr}(M^6)|_{m=0}$; retaining the bare thermal masses $m_{h,3}^2, m_{s,3}^2$ in $\operatorname{tr}(M^6)$ at $\lambda_{hs} = 1.60$ shifts $\Delta L$ slightly from `-4.04%` to `-3.44%` (`Tc = 76.303`, `L/T_c^4 = 2.3717`). Here `2L+1Llam` uses $\mu_4 = 2\pi T$, where $L_b = -0.2319$ accidentally suppresses the shift; varying $\mu_4 \in [\pi T, 4\pi T]$ multiplies it by up to $7\times$!)*

**Physical mechanism:** Two effects amplify the 1-loop breakdown at $\lambda_{hs} = 1.60$ even though a naive single-mode 3D coupling ratio evaluated at the 2-loop $T_c$ looks small ($\lambda_{hs,3}/(4\pi m_s(\phi_c, 0)) \approx 0.034\text{–}0.036$, and $\lambda_{hs,3}/(4\pi m_h(0, s_c)) \approx 0.045\text{–}0.049$ across $\lambda_{hs} \in [0.65, 1.60]$):
1. **$N_H = 4$ multiplicity** multiplies portal loops in the singlet phase, and large $\phi_c/T_c$ multiplies the cubic vertices $2\lambda_{hs,3}\phi_c$ in the Higgs phase.
2. **Parallel-phase leverage:** Because $c_s$ grows $4\times$ faster with $\lambda_{hs}$ than $c_h$, $L_{\text{tree}}/T_c^4$ *decreases* from `0.8961` (`0.65`) to `0.5127` (`1.60`) as $\lambda_{hs}$ approaches $\lambda_{hs}^* \approx 3.897$ (Theorem 1.3), magnifying any radiative shift $\delta\Delta V_3$ into a large shift in $T_c$ (`-11.15 GeV`) and an even larger shift in $L/T_c^4$ (`+117.6%`). This directly parallels the 1-loop-vs-2-loop breakdown reported for full-xSM two-step benchmarks BM8–BM12 in **`arXiv:2103.07467` Table 2** ($a_2 \in [1.5, 4.5]$, i.e. $\lambda_{hs} \in [0.75, 2.25]$, $b_4 = 0.3$, $b_3 = 0$, $\sin\theta = 0$; e.g., $L/T_c^4$: BM8 `0.068` (1L) → `0.21` (2L), BM10 `1.12` (1L) → `0.15` (2L), BM12 `3.24` (1L) → `0.26` (2L)), evaluated here specifically on the ungauged $O(4)\times\mathbb{Z}_2$ benchmark sequence of `solve.cpp`. Meanwhile, 2-loop $\overline{\text{MS}}$ reduces residual $\mu_3 \in [0.5T, 2T]$ scale variation to `0.53%–1.39%` (consistent with Gould and Tenkanen `arXiv:2104.04399`), and the `dim-6` shift grows $21\times$ from `-0.19%` (`0.65`) to `-4.04%` (`1.60`), quantifying the onset of **hard-scale DR breakdown** simultaneously with IR loop breakdown.

---

## 5. Theorem 3 — Exact Clausius–Clapeyron Identity, $\alpha$ Conventions, and GW Error-Amplification Bounds

**Theorem 3.**

1. **(Exact 3D Clausius–Clapeyron latent heat)** From $p(T) = \frac{T}{V_3}\ln Z_3(T)$, the phase-transition latent heat $L = \Delta e(T_c) = T_c\,\Delta(dp/dT)|_{T_c}$ equals
   $$\frac{L}{T_c^4} = \frac{1}{T_c^2}\left[\frac{1}{2}\frac{dm_{h,3}^2}{dT}\Delta\langle|\Phi|^2\rangle + \frac{1}{2}\frac{dm_{s,3}^2}{dT}\Delta\langle s^2\rangle + \frac{1}{4}\frac{d\lambda_{h,3}}{dT}\Delta\langle|\Phi|^4\rangle + \frac{1}{4}\frac{d\lambda_{s,3}}{dT}\Delta\langle s^4\rangle + \frac{1}{2}\frac{d\lambda_{hs,3}}{dT}\Delta\langle|\Phi|^2 s^2\rangle\right]_{T_c},$$
   where $\Delta\langle\mathcal{O}\rangle = \langle\mathcal{O}\rangle_H - \langle\mathcal{O}\rangle_S$ (equivalently on the lattice at fixed $a$, $L/T_c^4 = \frac{1}{Va^3 T_c^2}\Delta_{H-S}\langle dS_{\text{lat}}/dT\rangle_{T_c}$, matching `arXiv:2405.01191` Eq. (19) up to the $\Delta_{\text{high}-\text{low}} = -\Delta_{H-S}$ sign convention). The $1/a$ tadpole divergences cancel identically between the quartic $\frac{d\hat\lambda_i}{dT}\Delta\langle\mathcal{O}_4\rangle$ terms and the counterterm $T$-derivatives inside $\frac{d\hat m_i^2}{dT}\Delta\langle\mathcal{O}_2\rangle$. **`solve.cpp` line 756 commits two errors:** it omits all three quartic $\frac{d\lambda_{i,3}}{dT} = \lambda_i$ terms (and lines 714–715 drop $\lambda_{i,3}(T)$ and $\mu_3 = T$ running during Ferrenberg–Swendsen reweighting), **and** it divides by `T_c * T_c * T_c` instead of `T_c * T_c` (since $[d m_{i,3}^2/dT \cdot \Delta\langle|\Phi|^2\rangle] = \text{GeV}^2$), underestimating `alpha_lat_code` by an extra factor of $T_c \approx 65\text{–}100$.

2. **(Exact $\alpha$ convention ratios at $T_c$)** At $T_c$ ($\Delta p = 0$, $w_+ = \frac{4}{3}\rho_r$ with $\rho_r = \frac{\pi^2}{30}g_* T^4$), the trace-anomaly strength $\alpha_\theta = \frac{4}{3}\frac{\Delta\theta}{w_+}$ with $\theta = \frac{1}{4}(e - 3p)$ (Caprini et al., `arXiv:1910.13125`), enthalpy strength $\alpha_w = L/w_+$, energy strength $\alpha_e = L/\rho_r$, and `solve.cpp`'s formula $\alpha_{\text{code}} = L/(3\rho_r)$ satisfy:
   $$\alpha_w = 3\,\alpha_\theta, \qquad \alpha_e = 4\,\alpha_\theta, \qquad \frac{\alpha_{\text{code}}}{\alpha_\theta} = \frac{4}{3} \quad (+33.3\% \text{ systematic convention shift}).$$

3. **(Exact thin-wall error-amplification laws)** For $S_3/T = \frac{16\pi\sigma^3}{3(L\eta)^2} = S_*$ with supercooling $\eta = 1 - T_n/T_c \ll 1$ and $\beta/H_* = 2 S_*(1 - \eta)/\eta$ (`sympy`-verified):
   $$\frac{\partial\ln\eta}{\partial\ln\sigma} = \frac{3}{2}, \qquad \frac{\partial\ln\eta}{\partial\ln L} = -1, \qquad \frac{\partial\ln\eta}{\partial\ln S_*} = -\frac{1}{2}, \qquad \frac{\partial\ln(\beta/H_*)}{\partial\ln\eta} = -\frac{1}{1-\eta}.$$
   Hence at $S_* = 140$, a *first-order linearized* `10%` perturbative error in $\sigma/T_c^3$ induces a `15%` shift in $\eta_n$ and $\beta/H_*$ and shifts the nucleation rate $\Gamma \propto e^{-S_3/T}$ at fixed $T$ by $e^{0.30 \times 140} \in [1.739, 1.740] \times 10^{18}$ (the exact nonlinear `10%` shift gives $(1.1^{3/2}-1) = 15.37\%$ in $\eta_n$ and $e^{(1.1^3-1)\times 140} = e^{46.34} \approx 1.334 \times 10^{20}$ in $\Gamma$). In the sound-wave GW peak amplitude $h^2\Omega_{\text{sw}}(f_{\text{peak}}) \propto (H_*/\beta)\big(\frac{\kappa_{\text{sw}}\alpha}{1+\alpha}\big)^2$ (Caprini et al., `arXiv:1910.13125`), the `1L`-vs-`2L` error at $\lambda_{hs} = 1.60$ ($\alpha_\theta^{\text{1L}} = 0.03769$ vs $\alpha_\theta^{\text{2L}} = 0.01732$) amplifies to **`[4.73, 4.74]x`** under pure $\alpha^2$ scaling and **`[20.15, 20.16]x`** in the ultra-relativistic detonation fit $\kappa_D(\alpha) = \alpha/(0.73 + 0.083\sqrt{\alpha} + \alpha)$ (Espinosa et al., `arXiv:1004.4187`). $\square$

---

## 6. Theorem 4 — Exact Detailed-Balance Violation Proof and Complete 16-Shard Audit of `solve.cpp`

### Theorem 4 — Line-529 Detailed-Balance Violation

In `muca_sweep` (`solve.cpp` lines 513–529), after proposing $\Phi' = \Phi + \delta\Phi$ with squared norm `new_p2`, the Higgs Metropolis step updates `lat.phi` only upon acceptance, yet the immediately following singlet Metropolis step evaluates the portal term as `+ 0.5 * lhs * new_p2 * ds2` **unconditionally** — using the **rejected** trial norm `new_p2` instead of the current norm `cur_p2` on every rejected Higgs move (the *combined* rejection fraction across Higgs and singlet trials is $1 - \text{mean\_acceptance} = 16.5\%\text{–}34.9\%$ across the 16 shards).

**Proof & deterministic verification.** Let $\mathcal{K} = \mathcal{K}_s^{(\text{bug})} \mathcal{K}_\Phi$ be the sequential kernel. On a rejected Higgs proposal ($\Phi' \neq \Phi$), the conditional singlet acceptance ratio is $\min\big(1, \exp[-\Delta S_s - \hat\lambda_{hs}(\|\Phi'\|^2 - \|\Phi\|^2)\Delta(s^2)/2]\big)$ instead of $\min(1, \exp[-\Delta S_s])$. Because the symmetric box proposal satisfies $\mathbb{E}[\|\Phi'\|^2 - \|\Phi\|^2] = \frac{4}{3}\epsilon_\Phi^2 > 0$ and upward-action moves (larger $\|\Phi'\|^2$) are preferentially rejected, the singlet experiences a strictly positive effective mass shift $\delta\hat m_{s,\text{eff}}^2 = \hat\lambda_{hs}\mathbb{E}[\|\Phi'\|^2 - \|\Phi\|^2 \mid \text{Higgs rejected}] > 0$, destroying invariance of $\pi(\Phi, s) \propto \exp(-S_3[\Phi, s] - \eta(M))$.

On the exact 16-state discrete grid $(\phi, s) \in \{-1.5, -0.5, 0.5, 1.5\}^2$ with symmetric reflected nearest-neighbor proposals ($\lambda_h = \lambda_s = 0.5, \lambda_{hs} = 1.6, m_h^2 = m_s^2 = -0.5$), `verify.py` constructs the exact row-stochastic transition matrix $K$ and verifies:
- **Buggy `new_p2` kernel:** $\|\pi^\top K - \pi^\top\|_\infty = \mathbf{6.5922 \times 10^{-3}}$, stationary bias $\langle s^2\rangle = \mathbf{-10.06\%}$, $\langle \phi^2\rangle = \mathbf{+3.58\%}$ (fails Tamper Test `T9`).
- **Fixed `cur_p2` kernel:** $\|\pi^\top K - \pi^\top\|_\infty = \mathbf{2.78 \times 10^{-17}}$ (machine precision). $\square$

### Balanced Verification of What *Is* Correct in `solve.cpp`

For fairness, our independent checks confirm these parts of `solve.cpp` are exact:
- 1-loop thermal mass coefficients `c_h, c_s` (lines 812–816), $T=0$ singlet mass `m_s_phys_T0` (line 825), and `EW_global_min_ratio` (lines 826–827).
- Kinetic-term lattice coefficient `3.0 + 0.5*mh2` (lines 503, 526; $\frac{1}{2}\sum_\mu(\phi_{x+\hat\mu}-\phi_x)^2 = \sum_x(3\phi_x^2 - \phi_x\cdot\text{nb}_x)$).
- 1-loop tadpole counterterm signs and coefficients (lines 151–152).
- Microcanonical $O(4)$ overrelaxation step (lines 550–572), which preserves $|\Phi|^2, O_h, O_s, M$, and $S_3$ identically.
- Internal arithmetic reproducibility: across all 16 shards, `max_param_err = 4.50e-10` and `max_pert_err = 6.32e-09` (matching `solve.cpp`'s 1-loop finite-difference baseline using `dT = 0.002 * T_c` to all printed digits).

### Ten Concrete Bugs and Limitations Found in `solve.cpp`

1. **Negated 2-loop sunset counterterm + missing $\zeta = 0.08849(1)$** (lines 157–160; Corollary 1.1: up to `-47.57%` singlet shift, diverging as $-\ln(1/a)$).
2. **Detailed-balance violation** on line 529 (`new_p2` used on rejected Higgs proposals; Theorem 4: `-10.06%` $\langle s^2\rangle$ bias on toy grid).
3. **Complete tunneling failure:** Wang–Landau updates `eta` only once per sweep for 6 iterations (`wl_f = 0.5..0.015625`, no flatness check) and production discards the tuned step sizes (`acc = 0.651–0.835`), yielding **`total_round_trips = 0` on 16/16 shards** across all `2,048` Markov chains.
4. **UV-tadpole blowup in order parameter $M$** (line 901: `[-1.6, 1.6]`): normalizing by tree-level $\hat\phi_0^2 = \mathcal{O}(a)$ shifts the Higgs phase to `M_H = 1.636 > 1.6` at task 3 ($\lambda_{hs} = 0.65, aT = 1/6$), clamping configurations into bin `63`.
5. **Silent $T_c$ fallback & pure ULP Jackknife errors** (lines 729–732): `11/16` shards (`2,3,6,7,9,10,11,12,13,14,15`) never bracket equal weight and silently return `T_c = T_sim`; task 2's reported `T_c_err = 5.503840e-14` equals $\sqrt{15/16}\cdot 4\,\mathrm{ulp}(87.55692288)$ identically!
6. **Zero barrier & inverted phase jump** (lines 683–688): `5/16` shards (`3,7,11,12,15`) report `barrier_log = 0`, `sigma_over_T3 = 0`, and `dOs_over_V > 0` (same sign as `dOh_over_V > 0`), showing both halves of $M$ sample a single mixed/noisy mode.
7. **Non-nucleating benchmark window & invalid thin-wall extrapolation:** `16/16` shards give `pert.T_n = 0` because `solve.cpp`'s 1-loop thin-wall $S_3/T$ stays far above `140` over the entire scan `[0.445 T_c, 0.995 T_c]`: `min(S3/T) = 740.5` (`0.65`), `1469.9` (`0.90`), `3126.9` (`1.20`), `8628.0` (`1.60`). Only `2/16` lattice shards give `T_n > 0`: task 1 (`T_n = 35.36 GeV`, $\eta_n = 0.621$ far outside thin-wall validity) and task 8 (`T_n = 90.58 GeV`, `T_c_err = 15.30 GeV`).
8. **Missing quartic $\frac{d\lambda_{i,3}}{dT}$ and $\mu_3(T)$ terms + `1/T_c^3` dimensional bug:** reweighting (lines 714–715) omits $\lambda_{i,3}(T)$ and $\mu_3(T)$ running, and Clausius–Clapeyron latent heat (line 756) omits all three quartic terms **and** divides by `T_c^3` instead of `T_c^2` (extra factor of $1/T_c \sim 10^{-2}$).
9. **Non-standard $\alpha$ convention** ($\alpha_{\text{code}} = \frac{4}{3}\alpha_\theta$; Theorem 3.2) and 1-parameter sinusoidal ridge WKB upper bound for $\sigma_{\text{pert}}$ (lines 238–260), plus unimproved 1-loop 3D CW dropping imaginary parts (line 196).
10. **Physics omissions relative to `PC-012168`:** no $SU(2)_L \times U(1)_Y$ gauge fields or $A_0, B_0$ temporal scalars, no 2-loop thermal DR matching, no dimension-6 operators, no nonperturbative nucleation rate or real-time dynamical prefactor, and no LISA GW SNR calculation.

*(Minor note: line 307 computes `L_over_T4 = -dV_dT / T_c^2 < 0`, masked by `std::abs` on lines 309 and 364; line 543–545 is dead `update_eta` code.)*

### Complete 16-Shard Audit Table

All 16 raw shards are archived losslessly in `data/results_0.json.gz`–`data/results_15.json.gz` (`26,697` B raw, `11,564` B compressed, SHA-256s in `data/manifest.json`):

| ID | Label | Lattice | $aT$ | $T_c^{\text{1L}}$ | $T_c^{\text{lat}}$ | $\delta T_c^{\text{lat}}$ | $\alpha^{\text{1L}}_{\text{code}}$ | $\alpha^{\text{lat}}_{\text{code}}$ | $\sigma^{\text{1L}}/T^3$ | $\sigma^{\text{lat}}/T^3$ | Barrier | $\Delta O_h/V$ | $\Delta O_s/V$ | Acc | RT | $T_n^{\text{lat}}$ | $\beta/H_*^{\text{lat}}$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `xSM_lhs0.65_g0` | `16x16x32` | `0.3333` | `87.557` | `90.799` | `1.56e-01` | `0.01607` | `2.225e-05` | `1.662` | `0.0395` | `2.419` | `0.398` | `-0.310` | `0.768` | `0` | `0.00` | `0.0` |
| 1 | `xSM_lhs0.65_g1` | `20x20x40` | `0.2500` | `87.557` | `93.170` | `1.64e-01` | `0.01607` | `2.055e-05` | `1.662` | `0.0249` | `1.408` | `0.245` | `-0.166` | `0.799` | `0` | `35.36` | `171.2` |
| 2 | `xSM_lhs0.65_g2` | `24x24x48` | `0.2000` | `87.557` | `87.557` | `5.50e-14` | `0.01607` | `2.575e-05` | `1.662` | `0.1118` | `5.150` | `0.164` | `-0.077` | `0.819` | `0` | `0.00` | `0.0` |
| 3 | `xSM_lhs0.65_g3` | `32x32x64` | `0.1667` | `87.557` | `87.557` | `5.50e-14` | `0.01607` | `4.557e-04` | `1.662` | `0.0000` | `0.000` | `1.233` | `+0.436` | `0.835` | `0` | `0.00` | `0.0` |
| 4 | `xSM_lhs0.90_g0` | `16x16x32` | `0.3333` | `83.724` | `100.100` | `1.52e+01` | `0.01943` | `8.088e-06` | `2.581` | `0.0176` | `1.431` | `0.126` | `-0.060` | `0.754` | `0` | `0.00` | `0.0` |
| 5 | `xSM_lhs0.90_g1` | `20x20x40` | `0.2500` | `83.724` | `92.532` | `1.52e+00` | `0.01943` | `2.214e-05` | `2.581` | `0.0546` | `3.333` | `0.223` | `-0.107` | `0.787` | `0` | `0.00` | `0.0` |
| 6 | `xSM_lhs0.90_g2` | `24x24x48` | `0.2000` | `83.724` | `83.724` | `5.50e-14` | `0.01943` | `1.584e-05` | `2.581` | `0.1196` | `5.510` | `0.129` | `-0.077` | `0.809` | `0` | `0.00` | `0.0` |
| 7 | `xSM_lhs0.90_g3` | `32x32x64` | `0.1667` | `83.724` | `83.724` | `5.50e-14` | `0.01943` | `5.353e-04` | `2.581` | `0.0000` | `0.000` | `1.275` | `+0.447` | `0.825` | `0` | `0.00` | `0.0` |
| 8 | `xSM_lhs1.20_g0` | `16x16x32` | `0.3333` | `77.210` | `93.591` | `1.53e+01` | `0.02699` | `1.074e-05` | `4.591` | `0.0022` | `0.188` | `0.093` | `-0.006` | `0.724` | `0` | `90.58` | `8410.3` |
| 9 | `xSM_lhs1.20_g1` | `20x20x40` | `0.2500` | `77.210` | `77.210` | `1.10e-13` | `0.02699` | `2.561e-05` | `4.591` | `0.1618` | `8.092` | `0.190` | `-0.080` | `0.761` | `0` | `0.00` | `0.0` |
| 10 | `xSM_lhs1.20_g2` | `24x24x48` | `0.2000` | `77.210` | `77.210` | `1.10e-13` | `0.02699` | `1.072e-05` | `4.591` | `0.1283` | `5.913` | `0.104` | `-0.066` | `0.786` | `0` | `0.00` | `0.0` |
| 11 | `xSM_lhs1.20_g3` | `32x32x64` | `0.1667` | `77.210` | `77.210` | `1.10e-13` | `0.02699` | `7.215e-04` | `4.591` | `0.0000` | `0.000` | `1.438` | `+0.515` | `0.804` | `0` | `0.00` | `0.0` |
| 12 | `xSM_lhs1.60_g0` | `16x16x32` | `0.3333` | `65.385` | `65.385` | `5.50e-14` | `0.05025` | `9.640e-04` | `11.084` | `0.0000` | `0.000` | `3.200` | `+0.807` | `0.651` | `0` | `0.00` | `0.0` |
| 13 | `xSM_lhs1.60_g1` | `20x20x40` | `0.2500` | `65.385` | `65.385` | `5.50e-14` | `0.05025` | `6.746e-05` | `11.084` | `0.1835` | `9.174` | `0.658` | `-0.354` | `0.700` | `0` | `0.00` | `0.0` |
| 14 | `xSM_lhs1.60_g2` | `24x24x48` | `0.2000` | `65.385` | `65.385` | `5.50e-14` | `0.05025` | `3.147e-05` | `11.084` | `0.1945` | `8.965` | `0.121` | `-0.032` | `0.731` | `0` | `0.00` | `0.0` |
| 15 | `xSM_lhs1.60_g3` | `32x32x64` | `0.1667` | `65.385` | `65.385` | `5.50e-14` | `0.05025` | `1.261e-03` | `11.084` | `0.0000` | `0.000` | `1.903` | `+0.682` | `0.755` | `0` | `0.00` | `0.0` |

### 6.5 Fixed Solver (`solve_fixed.cpp`) and Controlled Nucleating 3D $O(4) \times \mathbb{Z}_2$ Benchmark

Keeping original `solve.cpp` and `data/` completely unmodified for audit reproducibility, **`solve_fixed.cpp`** (`54,151` B, SHA-256 `e79a38665032a2a9…`, zero warnings under `g++ -O3 -std=c++20 -fopenmp -Wall -Wextra`) implements every fix identified above:

1. Positive 2-loop sunset counterterm with $\zeta = 0.08849$ (`arXiv:2405.01191` Eqs. (25)–(26), (29)).
2. Detailed-balance fix: `cur_p2` instead of unconditionally proposed `new_p2` in the singlet Metropolis update (self-tested directly in C++ via the 16-state exact transition matrix: `6.592205e-03` → `2.775558e-17`, and matching the task-15 mass residual `-0.244430`, `-1.009897` identically).
3. Continuum-finite UV-subtracted order parameter $M = (\frac{1}{V}O_h - \frac{4\Sigma}{4\pi})/(aT_{\text{sim}}) - (\frac{1}{V}O_s - \frac{\Sigma}{4\pi})/(aT_{\text{sim}}) \to (\langle|\Phi|^2\rangle_{\overline{\text{MS}}} - \langle s^2\rangle_{\overline{\text{MS}}})/T_{\text{sim}}$ on wide symmetric bins `[-3.2, +3.8]` (`70` bins, `dm = 0.10`).
4. Independent adaptive step tuning for $\Phi$ (`acc_phi ≈ 0.48`) and $s$ (`acc_s ≈ 0.52`), retained across all stages; 22-window parallel Umbrella Sampling + log-space WHAM + gentle Berg multicanonical refinement (with **completely frozen** $\eta(M)$ in 8 independent production chains for exact detailed balance), plus 2 $O(4)$ overrelaxation sweeps and global $\mathbb{Z}_2$ singlet flips.
5. Exact fixed-$a$ 5-operator Ferrenberg–Swendsen reweighting and exact 5-term Clausius–Clapeyron latent heat (fixed `1/T_c^2` units, retaining all three $d\lambda_{i,3}/dT$ and counterterm $T$-derivatives at $\mu_3 = T$), cross-checked against direct finite-difference $-\frac{1}{Va^3 T_c^2}\frac{d}{dT}\ln(P_h/P_s)|_{T_c}$ (`max |L - L_fd| = 2.57e-07`), and reported in the standard trace-anomaly convention $\alpha_\theta = L/(4\rho_r)$.
6. Strict equal-weight bracketing with **no silent fallback** to `T_sim`.

**Nucleating two-step benchmark:** $\lambda_{hs} = 0.45$, $\lambda_s = 0.50$, $T_c^{\text{tree}} = 115.0\text{ GeV}$ (SM $v, m_h, g, g', y_t, g_*$ unchanged), yielding $m_s(T=0) = 139.99\text{ GeV}$, EW global-minimum ratio `4.02`, 1-loop $T_c^{\text{1L}} = 110.354\text{ GeV}$, $L^{\text{1L}}/T_c^4 = 0.6483$, $\sigma^{\text{1L}}_{\text{ridge}}/T_c^3 = 0.3061$, **$\min(S_3/T)_{\text{1L}} = 112.5 < 140$ ($T_n^{\text{1L}} = 88.79\text{ GeV}$, $\beta/H_*^{\text{1L}} = 383.5$)**, and 2-loop $T_c^{\text{2L}} = 112.024\text{ GeV}$, $L^{\text{2L}}/T_c^4 = 0.5516$ (`+17.5%` 1L-vs-2L latent-heat discrepancy; $\alpha_\theta^{\text{2L}} = 0.00389$). Deterministic fixed-seed results (`data_fixed/benchmark_results.json`, `13,164` B, SHA-256 `9c16fd5539315997…`, 8 OpenMP chains per run, `T_sim = 113.0 GeV` for `L = 8–12` and `114.0 GeV` for `L = 16`):

| Run | Lattice | $aT$ | $L_x aT$ | $T_c^{\text{lat}}$ [GeV] | $L/T_c^4$ (exact) | $L_{\text{fd}}/T_c^4$ | $L_{\text{mass-only}}/T_c^4$ | $\sigma/T_c^3$ | `barrier` | `rt` | `pflat` | `clamp` | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `fixed_L8_a3` | `8x8x16` | `1/3` | `2.67` | `129.19 ± 1.02` | `0.2933 ± 0.0254` | `0.2933` | `0.1589` | `0.0234 ± 0.0093` | `0.434` | **`12`** | `0.29` | `(0,6448)` | `valid` |
| `fixed_L12_a4` | `12x12x24` | `1/4` | `3.00` | `125.68 ± 2.83` | `0.2281 ± 0.0345` | `0.2281` | `0.1427` | `0.0010 ± 0.0121` | `0.023` | **`10`** | `0.18` | `(0,0)` | `valid` |
| `fixed_L10_a3` | `10x10x20` | `1/3` | `3.33` | `122.79 ± 1.73` | `0.2149 ± 0.0483` | `0.2149` | `0.1451` | `0.0124 ± 0.0097` | `0.325` | **`10`** | `0.29` | `(0,0)` | `valid` |
| `fixed_L12_a3` | `12x12x24` | `1/3` | `4.00` | `119.06 ± 0.78` | `0.2306 ± 0.0412` | `0.2306` | `0.1800` | `0.0170 ± 0.0112` | `0.606` | **`7`** | `0.17` | `(0,0)` | `valid` |
| `fixed_L16_a3` | `16x16x32` | `1/3` | `5.33` | **`115.36 ± 0.79`** | **`0.5455 ± 0.0159`** | **`0.5455`** | `0.4995` | **`0.0759 ± 0.0196`** | **`4.423`** | `0` | `0.00` | `(0,0)` | `valid` |
| `ablate_buggy_sunset_L8_a3` | `8x8x16` | `1/3` | `2.67` | — | — | — | — | — | — | `26` | `0.53` | `(203,2266)` | **rejected** (`br=0`) |
| `ablate_buggy_newp2_L8_a3` | `8x8x16` | `1/3` | `2.67` | — | — | — | — | — | — | `12` | `0.15` | `(0,7846)` | **rejected** (`br=0`) |

**Key findings & honest caveats from `solve_fixed.cpp`:**
- **Real coexistence tunneling restored:** `39` total full round trips across the fixed suite (`12, 10, 7, 10` on `L=8–12`, vs `0/16` in original `solve.cpp`), zero clamping on all `L >= 10` lattices, and exact Clausius–Clapeyron agreement (`max |L - L_fd| = 2.57e-07`, verified independently in `verify.py`).
- **Monotonic finite-volume convergence toward 2-loop 3D $\overline{\text{MS}}$:** $T_c(L)$ decreases monotonically with physical box width $L_x aT$ (`129.19 → 125.68 → 122.79 → 119.06 → 115.36 GeV`, approaching $T_c^{\text{2L}} = 112.02\text{ GeV}$ — consistent with $O(4)$ Goldstone modes lowering the Higgs-phase finite-volume free energy relative to the $\mathbb{Z}_2$ singlet). At `16x16x32`, $L/T_c^4 = 0.5455 \pm 0.0159$ agrees with 2-loop $0.5516$ at **`-0.39σ`** while ruling out 1-loop $0.6483$ at **`-6.47σ`**! The mass-only formula (`0.4995`) omits `8.4%` of the latent heat even after fixing the `1/T_c^3` dimensional bug, and the lattice finite-volume surface tension $\sigma/T_c^3 = 0.0759 \pm 0.0196$ sits $4\times$ below the 1-loop ridge upper bound `0.3061`.
- **Single-bug ablations:** On the exact same `L=8, aT=1/3` seed where `fixed_L8_a3` cleanly brackets $T_c$, re-introducing *either* the negated sunset counterterm *or* the line-529 `new_p2` bug destroys equal-weight bracketing within `[0.85 T_sim, 1.15 T_sim]` and is explicitly rejected with zero silent fallback.
- **Honest limitations:** `fixed_L16_a3` has `rt = 0` and `pflat = 0.00` because its `4.42` barrier requires longer Berg refinement to tunnel repeatedly (its 8 independent chains split 4/4 between Higgs and Singlet under frozen Umbrella-WHAM+Berg weights, so its jackknife error reflects inter-chain spread rather than full single-chain ergodicity), and `fixed_L8_a3` still shows minor upper-tail clamping (`6448` / `192,000` sweeps, `3.4%`). Continuum extrapolation ($a \to 0$ at fixed $L_{\text{phys}}$), larger-volume ergodic tunneling at $L \ge 16$, dynamical $SU(2)_L \times U(1)_Y$ gauge fields, $A_0/B_0$ temporal scalars, 2-loop DR matching, and real-time nucleation prefactors for a LISA-visible benchmark remain **open**.

---

## 7. Reproduced Literature Material vs. New Results, Regime Map, and Open Questions

| Item | Status | Exact primary-source attribution / new contribution |
|---|---|---|
| 3D power counting $\omega = 3 - E/2 - V$ & super-renormalizability | **Reproduced** | Standard 3D EFT (Farakos et al. `hep-lat/9412091`; Laine `hep-lat/9504001`). |
| 1-loop & 2-loop $\overline{\text{MS}}$-to-lattice mass matching ($c_{1,i}, c_{2,i}, \Sigma, \zeta = 0.08849(1)$) | **Reproduced** (pure-scalar limit) | `arXiv:2405.01191` Eqs. (25)–(26) and (29) ($\bar g = \bar g' = 0$, $a_2 = 2\lambda_{hs}, b_4 = \lambda_s$); `hep-lat/9504001` preprint Eqs. (24)–(25), (32) [`i1`], (34)–(35) [`Ia`,`i2`], (69) [`d32`]. Independently re-derived over all $5^4$ tensor components in `sympy` + RG invariance verified. |
| 1-loop quartic DR matching ($c_{\lambda_h}, c_{\lambda_s}, c_{\lambda_{hs}}$) & dim-6 $c_{6,0}, c_{0,6}$ | **Reproduced** (pure-scalar limit) | `arXiv:2103.07467` Eqs. (33), (35), (37), (46)–(47) under $\phi^\dagger\phi = \frac{1}{2}|\Phi|^2$, $a_2 = 2\lambda_{hs}, b_4 = \lambda_s$. |
| Two-step 1L-vs-2L perturbative breakdown & $\mu_3$ stabilization | **Reproduced qualitatively** on ungauged `solve.cpp` points | Analogous to full-xSM Table 2 (BM8–BM12) of `arXiv:2103.07467` and RG analysis of `arXiv:2104.04399`; quantitative table evaluated specifically on `solve.cpp`'s $O(4)\times\mathbb{Z}_2$ benchmark sequence ($\lambda_{hs} \in [0.30, 1.60], \lambda_s = 0.50, T_c^{\text{tree}} = 95\text{ GeV}$). |
| Lattice Clausius–Clapeyron latent heat identity & $\alpha_\theta$ / $\kappa_D$ definitions | **Reproduced** | `arXiv:2405.01191` Eq. (19), `arXiv:1910.13125`, `arXiv:1004.4187`. |
| Coexistence geometry ($\sqrt{\lambda_h\lambda_s}$, $\lambda_{hs}^*$, $\lambda_{hs}^{(m_h=0)}$) & 16-task sunset sign-error residual brackets | **New** (specific to `solve.cpp`) | Certified 80-dps `arb` outward-rounded brackets for `solve.cpp`'s exact parameter suite (Corollary 1.1). |
| All-orders Leibniz bounds on $J_B(y^2)$ ($R_4, R_6$) certified by 80-dps `acb.integral` + analytic tail at $R=45$ | **New** | Rigorous ball-arithmetic certification at $y \in [0.5, 4.0]$ (incl. $y = 3.75$ matching $m_s(\phi_c,0)/T_c \approx 3.751$) and exact GW amplification brackets (`[4.73, 4.74]x`, `[20.15, 20.16]x`). |
| Exact deterministic 16-state transition-matrix detailed-balance defect proof & 16-shard forensic audit | **New** | Proves `solve.cpp` line-529 `new_p2` bias (`6.5922e-03` vs `2.78e-17`), documents all 10 bugs (incl. the `1/T_c^3` dimensional error on line 756 and ULP noise on task 2) alongside correct parts across all 16 bundled shards. |
| Fixed solver `solve_fixed.cpp` & controlled nucleating multi-volume benchmark + single-bug ablations | **New** (Revision 1) | Restores real coexistence tunneling (`rt = 7–12` on $L=8\text{–}12$), exact 5-term Clausius–Clapeyron (`|L - L_fd| <= 2.57e-07`), monotonic $T_c(L)$ convergence toward $T_c^{\text{2L}}$, and `16^2 x 32` agreement with 2L `L/T_c^4` at `-0.39σ` vs `-6.47σ` for 1L. |

### Verified Literature Regime Map

| Study | Scope | Relevance to `PC-012168` & this partial result |
|---|---|---|
| Caprini et al. (`arXiv:1910.13125`, 2020) | LISA SGWB review | Defines trace-anomaly $\alpha_\theta = \frac{4}{3}\Delta\theta/w_+$ and sound-wave $h^2\Omega_{\text{sw}}$ parametrization used in Theorem 3. |
| Croon et al. (`arXiv:2009.10080`, 2021) | EFT vs daisy PT uncertainties | Shows conventional daisy-resummed 1-loop scale dependence causes 2–3 orders of magnitude uncertainty in peak GW amplitude. |
| Niemi, Schicho & Tenkanen (`arXiv:2103.07467`, 2021) | 2-loop xSM EWPT | Finds $20\%\text{–}50\%$ (and larger at sizable scalar couplings) deviations from 1-loop in $T_c$ and strength; directly consistent with our Theorem 2 (`+18.8%` to `+117.6%` in $L/T_c^4$). |
| Gould & Tenkanen (`arXiv:2104.04399`, 2021) | High-$T$ RG scale dependence | Shows 2-loop order is required to recover RG-scale stability at high $T$; matches our `0.53%–1.39%` 2-loop $\mu_3$ band vs unimproved 1-loop. |
| Gould, Güyer & Rummukainen (`arXiv:2205.07238`, 2022) | 3D $SU(2)$+Higgs lattice + nucleation | Computes $T_c$, $L$, $\sigma$, and bubble nucleation rate nonperturbatively after integrating out heavy BSM fields; compares with perturbation theory. |
| Niemi, Ramsey-Musolf & Xia (`arXiv:2405.01191`, 2024) | xSM lattice (dynamical singlet) | Equilibrium lattice study in heavy/light singlet regimes (crossover at small mixing despite tree-level barrier); light-singlet nucleation still perturbative. |
| Gil & López Miras (`arXiv:2611.20938`, 2026) | 3D EFT nucleation with HDOs | Consistent perturbative framework for higher-dimensional operators in scalar bubble nucleation (modest corrections in moderately strong regime). |
| Zhou & Bian (`arXiv:2611.18794`, 2026) | 3D real-scalar lattice nucleation | Extended-ensemble multicanonical HMC + Langevin continuum-extrapolated rate; reports $\sim 6.6\%$ discrepancy vs 1-loop perturbative prediction. |

**What remains open for `PC-012168`:** To resolve `PC-012168` fully requires (i) keeping dynamical $SU(2)_L \times U(1)_Y$ gauge fields (and temporal scalars where light) alongside the dynamical singlet on the lattice with exact 2-loop $\overline{\text{MS}}$-to-lattice matching (including $\zeta = 0.08849(1)$ and gauge constants), (ii) performing full 2-loop 4D-to-3D DR matching with explicit dimension-6/8 error control at sizable scalar couplings ($\lambda_{hs} \gtrsim 1$), (iii) choosing LISA-visible benchmarks that actually nucleate (unlike `lhs = 0.65–1.60` at $T_c^{\text{tree}} = 95\text{ GeV}$), and (iv) measuring the continuum-extrapolated nonperturbative nucleation rate (statistical barrier + real-time dynamical prefactor) to pin down $(T_n, \alpha_\theta, \beta/H_*)$.

---

## 8. Verified References

1. C. Caprini et al., *Detecting gravitational waves from cosmological phase transitions with LISA: an update*, *JCAP* **03** (2020) 024, [`arXiv:1910.13125`](https://arxiv.org/abs/1910.13125).
2. O. Gould, S. Güyer, and K. Rummukainen, *First-order electroweak phase transitions: A nonperturbative update*, *Phys. Rev. D* **106**, 114507 (2022), [`doi:10.1103/PhysRevD.106.114507`](https://doi.org/10.1103/PhysRevD.106.114507), [`arXiv:2205.07238`](https://arxiv.org/abs/2205.07238).
3. L. Niemi, M. J. Ramsey-Musolf, and G. Xia, *Nonperturbative study of the electroweak phase transition in the real scalar singlet extended Standard Model*, *Phys. Rev. D* **110**, 115016 (2024), [`doi:10.1103/PhysRevD.110.115016`](https://doi.org/10.1103/PhysRevD.110.115016), [`arXiv:2405.01191`](https://arxiv.org/abs/2405.01191).
4. L. Gil and J. López Miras, *A consistent (3D) EFT expansion of the bubble nucleation rate. Part I: scalar theories*, [`arXiv:2611.20938`](https://arxiv.org/abs/2611.20938) (2026).
5. J. Zhou and L. Bian, *Nonperturbative lattice simulation of the nucleation rate in thermal first-order phase transitions*, [`arXiv:2611.18794`](https://arxiv.org/abs/2611.18794) (2026).
6. D. Croon, O. Gould, P. Schicho, T. V. I. Tenkanen, and G. White, *Theoretical uncertainties for cosmological first-order phase transitions*, *JHEP* **04** (2021) 055, [`doi:10.1007/JHEP04(2021)055`](https://doi.org/10.1007/JHEP04(2021)055), [`arXiv:2009.10080`](https://arxiv.org/abs/2009.10080).
7. O. Gould and T. V. I. Tenkanen, *On the perturbative expansion at high temperature and implications for cosmological phase transitions*, *JHEP* **06** (2021) 069, [`doi:10.1007/JHEP06(2021)069`](https://doi.org/10.1007/JHEP06(2021)069), [`arXiv:2104.04399`](https://arxiv.org/abs/2104.04399).
8. L. Niemi, P. Schicho, and T. V. I. Tenkanen, *Singlet-assisted electroweak phase transition at two loops*, *Phys. Rev. D* **103**, 115035 (2021), [`doi:10.1103/PhysRevD.103.115035`](https://doi.org/10.1103/PhysRevD.103.115035), [`arXiv:2103.07467`](https://arxiv.org/abs/2103.07467).
9. O. Gould, J. Kozaczuk, L. Niemi, M. J. Ramsey-Musolf, T. V. I. Tenkanen, and D. J. Weir, *Nonperturbative analysis of the gravitational waves from a first-order electroweak phase transition*, *Phys. Rev. D* **100**, 115024 (2019), [`doi:10.1103/PhysRevD.100.115024`](https://doi.org/10.1103/PhysRevD.100.115024), [`arXiv:1903.11604`](https://arxiv.org/abs/1903.11604).
10. T. Brauner, T. V. I. Tenkanen, A. Tranberg, A. Vuorinen, and D. J. Weir, *Dimensional reduction of the Standard Model coupled to a new singlet scalar field*, *JHEP* **03** (2017) 007, [`doi:10.1007/JHEP03(2017)007`](https://doi.org/10.1007/JHEP03(2017)007), [`arXiv:1609.06230`](https://arxiv.org/abs/1609.06230).
11. A. Ekstedt, O. Gould, and J. Löfgren, *Radiative first-order phase transitions to next-to-next-to-leading order*, *Phys. Rev. D* **106**, 036012 (2022), [`doi:10.1103/PhysRevD.106.036012`](https://doi.org/10.1103/PhysRevD.106.036012), [`arXiv:2205.07241`](https://arxiv.org/abs/2205.07241).
12. A. Ekstedt, P. Schicho, and T. V. I. Tenkanen, *DRalgo: a package for effective field theory approach for thermal phase transitions*, *Comput. Phys. Commun.* **288**, 108725 (2023), [`doi:10.1016/j.cpc.2023.108725`](https://doi.org/10.1016/j.cpc.2023.108725), [`arXiv:2205.08815`](https://arxiv.org/abs/2205.08815).
13. K. Farakos, K. Kajantie, K. Rummukainen, and M. Shaposhnikov, *3d physics and the electroweak phase transition: a framework for lattice Monte Carlo analysis*, *Nucl. Phys. B* **442**, 317–363 (1995), [`doi:10.1016/0550-3213(95)80129-4`](https://doi.org/10.1016/0550-3213(95)80129-4), [`arXiv:hep-lat/9412091`](https://arxiv.org/abs/hep-lat/9412091).
14. M. Laine, *Exact relation of lattice and continuum parameters in three-dimensional SU(2)+Higgs theories*, *Nucl. Phys. B* **451**, 484–504 (1995), [`doi:10.1016/0550-3213(95)00356-W`](https://doi.org/10.1016/0550-3213(95)00356-W), [`arXiv:hep-lat/9504001`](https://arxiv.org/abs/hep-lat/9504001).
15. K. Kajantie, M. Laine, K. Rummukainen, and M. Shaposhnikov, *Generic rules for high temperature dimensional reduction and their application to the Standard Model*, *Nucl. Phys. B* **458**, 90–136 (1996), [`doi:10.1016/0550-3213(95)00549-8`](https://doi.org/10.1016/0550-3213(95)00549-8), [`arXiv:hep-ph/9508379`](https://arxiv.org/abs/hep-ph/9508379).
16. J. R. Espinosa, T. Konstandin, J. M. No, and G. Servant, *Energy budget of cosmological first-order phase transitions*, *JCAP* **06** (2010) 028, [`doi:10.1088/1475-7516/2010/06/028`](https://doi.org/10.1088/1475-7516/2010/06/028), [`arXiv:1004.4187`](https://arxiv.org/abs/1004.4187).

---

## 9. Verification & Tamper Tests

Run `PYTHONDONTWRITEBYTECODE=1 sh verify.sh` (deterministic, ~42 s, Python-only, zero network access). It verifies:

- Archive integrity (`solve.cpp` + 16 deterministic `gzip -9 -n` shards with `mtime=0`, `FNAME=0`, SHA-256 digests).
- All symbolic proofs and 80-dps `arb` brackets of Theorems 1–4.
- Fixed solver (`solve_fixed.cpp`) and controlled nucleating benchmark (`data_fixed/benchmark_results.json`): SHA-256 locks, fix presence checks, exact 1L/2L baseline checks, exact bare-mass & DB-16 self-tests, independent 5-term Clausius–Clapeyron reconstruction matching `L_fd`, monotonic finite-volume $T_c(L)$ convergence, round trips, and single-bug ablation rejections.
- **16 fail-closed tamper tests** (`T1`–`T16`): corrupted gzip byte, flipped `solve.cpp` byte, negated 2-loop sunset sign in RG check, factor-of-2 error in $H_{\overline{\text{MS}}}$, sub-threshold $\lambda_{hs}=0.20$ interior-minimum check, wrong $\lambda_{hs}^*$ bracket, wrong dim-6 $c_3$, wrong $\alpha_{\text{code}}/\alpha_\theta$ ratio, buggy line-529 `new_p2` kernel failing zero-residual detailed balance, mutated shard `T_c_GeV`, missing shard (`15/16`), mutated shard `c_h`, synthetic forbidden privacy token, CRLF/trailing whitespace, mutated `L_over_T4` in `data_fixed/benchmark_results.json` failing Clausius–Clapeyron, and reverting `cur_p2` to `new_p2` in `solve_fixed.cpp`.
- Complete privacy and hygiene scan across every file in the repository (skipping `.git/` and `trace/`), including all 16 decompressed `.json.gz` payloads, `solve_fixed.cpp`, and `data_fixed/benchmark_results.json`, using irreversible SHA-256 digests and structural regexes (zero raw private literals embedded in `verify.py`).
