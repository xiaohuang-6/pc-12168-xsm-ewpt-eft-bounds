#!/usr/bin/env python3
"""Standalone deterministic verifier for PC-012168 (partial result).

Verifies:
  1. Archive integrity: scrubbed solve.cpp, all 16 deterministic gzip -9 -n
     shards (mtime=0, FNAME=0), and SHA-256 digests against data/manifest.json.
  2. Theorem 1: Super-renormalizable 3D power counting, sympy Wick-contraction
     derivation of 1-loop tadpole and 2-loop sunset tensors for O(4) x Z_2,
     exact 2-loop RG invariance of V_3^(2) on both axes, Hessian saddle-point
     proof ruling out interior minima for lambda_hs > sqrt(lambda_h * lambda_s),
     80-dps arb brackets for lambda_hs* (L_tree = 0) and lambda_hs^(mh0), and
     all 16 UV-divergent sunset sign-error residuals in solve.cpp.
  3. Theorem 2: Exact sympy 1-loop DR scalar quartic matching coefficients and
     tr(M^6) dimension-6 coefficients; exact 3D tree / 1-loop / 2-loop MS-bar
     (mu_3 = T, 0.5T, 2T) + dim-6 + 1-loop-lambda phase-transition comparison
     across lambda_hs in {0.30, 0.45, 0.65, 0.90, 1.20, 1.60}; rigorous 80-dps
     arb + analytic-tail enclosures of J_B(y^2) vs dim-4 and dim-4+dim-6 high-T
     truncations, Leibniz two-sided bounds, and convergence-radius proof |y|=2*pi.
  4. Theorem 3: Exact Clausius-Clapeyron latent heat identity (incl. omitted
     quartic d(lambda)/dT terms), alpha convention ratios, exact thin-wall
     sensitivity laws via sympy, and 80-dps arb GW-amplitude amplification
     brackets.
  5. Theorem 4: Exact deterministic finite-grid transition-matrix proof of
     detailed-balance violation on solve.cpp line 529 (new_p2 vs cur_p2) and
     exact positive mean bias; independent verification of all 16 shards'
     parameters, 1-loop baselines, ULP fallback noise, UV-tadpole clamping,
     min(S3/T) non-nucleation diagnosis, and balanced check of exact parts.
  6. Fixed solver (solve_fixed.cpp) and controlled nucleating 3D O(4) x Z_2
     benchmark (data_fixed/benchmark_results.json): source/data SHA-256 locks,
     exact 1L/2L perturbative verification, exact bare-mass & DB-16 self-tests,
     independent 5-term Clausius-Clapeyron reconstruction matching L_fd,
     multi-volume convergence, round trips, and single-bug ablation checks.
  7. 16 non-tautological fail-closed tamper tests invoking real verifier checks.
  8. Privacy & hygiene scan across all repository files (incl. decompressed
     data/*.json.gz, solve_fixed.cpp, and data_fixed/benchmark_results.json)
     using irreversible SHA-256 digests and structural regexes.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

import flint
import numpy as np
import sympy as sp
from flint import acb, arb, ctx, fmpq
from scipy.optimize import brentq, minimize_scalar

ctx.dps = 80
ROOT = Path(__file__).resolve().parent

# Standard Model & benchmark inputs matching solve.cpp verbatim
N_H = 4
V_EW_STR = "246.22"
M_H_STR = "125.1"
G_STR = "0.652"
GP_STR = "0.357"
YT_STR = "0.993"
LS_STR = "0.50"
G_STAR_STR = "107.75"
TC_TREE_STR = "95.0"
SIGMA_WATSON_STR = "3.17591153562522"
ZETA_LAT_STR = "0.08849"
S3_TARGET = 140.0

V_EW = float(V_EW_STR)
M_H = float(M_H_STR)
LH = (M_H * M_H) / (2.0 * V_EW * V_EW)
LS = float(LS_STR)
G_SU2 = float(G_STR)
GP_U1 = float(GP_STR)
Y_TOP = float(YT_STR)
G_STAR = float(G_STAR_STR)
TC_TREE = float(TC_TREE_STR)
MU_H_SQ = -0.5 * M_H * M_H
SIGMA_WATSON = float(SIGMA_WATSON_STR)
ZETA_LAT = float(ZETA_LAT_STR)
PI = math.pi
ZETA3 = 1.2020569031595942
GAMMA_E = 0.5772156649015329
CB_ROOT = 4.0 * PI * math.exp(-GAMMA_E)

# Irreversible SHA-256 digests for hygiene/privacy scanning (no raw literals)
FORBIDDEN_TOKEN_HASHES = {
    "8c539ae423530aada3e6c95a75a97b23d1fe4e357258ac23de4fefb37136a24d",
    "b38a2e299618bbe51a6507a51941f8e13413cf7eee1b14ce49287c965c858396",
    "2c39f415bd606dce865ae476aa12f68d3333380135639dfb39b9a38aa3624c97",
    "b92abc18874ffa7bef3f50b8afc94141d8af45f0053529dc24257a7dea388b24",
    "a4085f1c07d01a998df30bc7dbc18e0c8de607a3aaf41002e7a5fdcff758d196",
    "57a4674dc1e772291c45d703d128ad13011e4dd769b1a756fea107431072de8a",
    "7d8f4efd71c08133a8c332b4dd3c9bbe0dc7cf9ec55351eb2cd9536ffb7dee8f",
    "d185a63d4ca9a1d44b0fc345fab509d15e337f0f57901a4c4974866d92203a85",
    "32119eab4ae12e0d57c43006c8bd38f6fc2ca3885b7ca8432dd15fb2046d927a",
    "5b6e315539104029d60a91140ea0870099bf294e4021f818eb48f39618a05583",
}
FORBIDDEN_PATH_HASHES = {
    "b92abc18874ffa7bef3f50b8afc94141d8af45f0053529dc24257a7dea388b24",
    "8001c27439650c5c5a6b4ed94163b5ddeb4476362c71380e613fa20dfffcef50",
    "4ea140588150773ce3aace786aeef7f4049ce100fa649c94fbbddb960f1da942",
}
FORBIDDEN_HOST_PREFIX_HASHES = {
    "fad9ac0e3018dfb8ec1c25ceaa5b32c7416fa282c0cf4b7cbf11de157037cc7c",
    "428821350e9691491f616b754cd8315fb86d797ab35d843479e732ef90665324",
}
FORBIDDEN_DRAFT_HASHES = {
    "5f54b92bed6787c15388f035fb13f3b39744edc81df7a535a14b01ceb26f9518",
    "2fd0427398113f29591afc7005a8e9251ee4d0e35a09f9e10a79bc5e0fd0600a",
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fmt_scaled_int(n: int, decimals: int) -> str:
    if decimals == 0:
        return str(n)
    sign = "-" if n < 0 else ""
    a = abs(n)
    q, r = divmod(a, 10 ** decimals)
    return f"{sign}{q}.{r:0{decimals}d}"


def arb_bracket(x: arb, decimals: int = 8) -> tuple[int, int, str, str]:
    """Return outward-rounded decimal bracket [lo, hi] strictly enclosing arb ball x."""
    if not x.is_finite():
        raise ValueError("non-finite arb ball")
    scale = arb(10) ** decimals
    y = x * scale
    lo_b = y.lower().floor()
    hi_b = y.upper().ceil()
    lo_i = int(lo_b.unique_fmpz())
    hi_i = int(hi_b.unique_fmpz())
    lo_q = arb(fmpq(lo_i, 10 ** decimals))
    hi_q = arb(fmpq(hi_i, 10 ** decimals))
    if not (bool(lo_q <= x) and bool(x <= hi_q)):
        raise ValueError(f"outward bracket failed containment for {x}")
    return lo_i, hi_i, fmt_scaled_int(lo_i, decimals), fmt_scaled_int(hi_i, decimals)


def arb_str_exact(s: str) -> arb:
    """Convert decimal literal string to exact rational-backed arb ball."""
    fr = Fraction(s)
    return arb(fmpq(fr.numerator, fr.denominator))


# ---------------------------------------------------------------------------
# 1. Archive & manifest verification
# ---------------------------------------------------------------------------

def verify_archive(
    root: Path = ROOT,
    override_shard_bytes: dict[int, bytes] | None = None,
    override_solve_bytes: bytes | None = None,
) -> tuple[dict, list[dict], bytes]:
    manifest_path = root / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["problem_id"] != "PC-012168":
        raise ValueError("unexpected problem_id in manifest")

    solve_bytes = override_solve_bytes if override_solve_bytes is not None else (root / "solve.cpp").read_bytes()
    solve_sha = hashlib.sha256(solve_bytes).hexdigest()
    if solve_sha != manifest["solve_cpp"]["sha256"] or len(solve_bytes) != manifest["solve_cpp"]["bytes"]:
        raise ValueError("solve.cpp SHA-256 or byte length mismatch")

    entries = manifest["shards"]
    if len(entries) != 16:
        raise ValueError(f"expected 16 shards, got {len(entries)}")

    shards: list[dict] = []
    tot_raw = 0
    tot_gz = 0
    for idx, ent in enumerate(entries):
        if ent["task_id"] != idx:
            raise ValueError(f"task_id ordering mismatch at {idx}")
        gz_path = root / ent["file"]
        gz_bytes = override_shard_bytes[idx] if (override_shard_bytes and idx in override_shard_bytes) else gz_path.read_bytes()
        if hashlib.sha256(gz_bytes).hexdigest() != ent["gz_sha256"] or len(gz_bytes) != ent["gz_bytes"]:
            raise ValueError(f"gz SHA-256/size mismatch for shard {idx}")
        if gz_bytes[4:8] != b"\x00\x00\x00\x00":
            raise ValueError(f"non-zero gzip mtime in shard {idx}")
        if (gz_bytes[3] & 0x08) != 0:
            raise ValueError(f"gzip FNAME flag set in shard {idx}")
        raw_bytes = gzip.decompress(gz_bytes)
        if hashlib.sha256(raw_bytes).hexdigest() != ent["raw_sha256"] or len(raw_bytes) != ent["raw_bytes"]:
            raise ValueError(f"raw SHA-256/size mismatch for shard {idx}")
        tot_raw += len(raw_bytes)
        tot_gz += len(gz_bytes)
        obj = json.loads(raw_bytes.decode("utf-8"))
        if obj["task_id"] != idx or obj["pc"] != "PC-012168":
            raise ValueError(f"shard {idx} metadata mismatch")
        shards.append(obj)

    if tot_raw != manifest["total_raw_bytes"] or tot_gz != manifest["total_gz_bytes"]:
        raise ValueError("manifest byte totals mismatch")
    return manifest, shards, solve_bytes


# ---------------------------------------------------------------------------
# 2. Theorem 1: Super-renormalizable matching, RG invariance, coexistence,
#    and sunset sign-error residuals
# ---------------------------------------------------------------------------

def verify_theorem1_symbolic(sunset_sign: int = 1, h_coeff_num: int = 1) -> dict:
    # Power counting in d=3: E external legs, V quartic vertices => I=(4V-E)/2, L=I-V+1
    V_sym, E_sym = sp.symbols("V E", integer=True, positive=True)
    I_sym = (4 * V_sym - E_sym) / 2
    L_sym = I_sym - V_sym + 1
    omega = sp.simplify(3 * L_sym - 2 * I_sym)
    if sp.simplify(omega - (3 - E_sym / 2 - V_sym)) != 0:
        raise ValueError("3D power counting formula mismatch")
    # 2-pt: omega = 2 - V (V=1 -> 1 linear, V=2 -> 0 log, V>=3 -> <0 finite)
    # 4-pt: omega = 1 - V (V=1 -> 0 tree, V>=2 -> <0 finite => beta_lambda = 0)
    assert omega.subs({E_sym: 2, V_sym: 1}) == 1
    assert omega.subs({E_sym: 2, V_sym: 2}) == 0
    assert omega.subs({E_sym: 2, V_sym: 3}) == -1
    assert omega.subs({E_sym: 4, V_sym: 2}) == -1

    # Exact Wick-contraction tensor derivation for O(4) x Z_2 scalar EFT
    p0, p1, p2, p3, s = sp.symbols("p0 p1 p2 p3 s", real=True)
    fields = [p0, p1, p2, p3, s]
    mh2, ms2, lh, ls, lhs = sp.symbols("mh2 ms2 lh ls lhs", real=True)
    phi2 = p0 ** 2 + p1 ** 2 + p2 ** 2 + p3 ** 2
    Vpot = (
        sp.Rational(1, 2) * mh2 * phi2
        + sp.Rational(1, 4) * lh * phi2 ** 2
        + sp.Rational(1, 2) * ms2 * s ** 2
        + sp.Rational(1, 4) * ls * s ** 4
        + sp.Rational(1, 2) * lhs * phi2 * s ** 2
    )
    g4: dict[tuple[int, int, int, int], sp.Expr] = {}
    for a in range(5):
        for b in range(5):
            for c in range(5):
                for d in range(5):
                    val = sp.diff(Vpot, fields[a], fields[b], fields[c], fields[d])
                    if val != 0:
                        g4[(a, b, c, d)] = val

    c1_hh = sp.simplify(sp.Rational(1, 2) * sum(g4.get((0, 0, k, k), 0) for k in range(4)))
    c1_hs = sp.simplify(sp.Rational(1, 2) * g4.get((0, 0, 4, 4), 0))
    c1_sh = sp.simplify(sp.Rational(1, 2) * sum(g4.get((4, 4, k, k), 0) for k in range(4)))
    c1_ss = sp.simplify(sp.Rational(1, 2) * g4.get((4, 4, 4, 4), 0))
    if (
        sp.simplify(c1_hh - 6 * lh) != 0
        or sp.simplify(c1_hs - lhs) != 0
        or sp.simplify(c1_sh - 4 * lhs) != 0
        or sp.simplify(c1_ss - 3 * ls) != 0
    ):
        raise ValueError("1-loop tadpole coefficient mismatch")

    c2_h = sp.simplify(sp.Rational(1, 6) * sum(val ** 2 for (a, _, _, _), val in g4.items() if a == 0))
    c2_s = sp.simplify(sp.Rational(1, 6) * sum(val ** 2 for (a, _, _, _), val in g4.items() if a == 4))
    if sp.simplify(c2_h - (12 * lh ** 2 + 2 * lhs ** 2)) != 0:
        raise ValueError("2-loop sunset c2_h mismatch")
    if sp.simplify(c2_s - (6 * ls ** 2 + 8 * lhs ** 2)) != 0:
        raise ValueError("2-loop sunset c2_s mismatch")

    # Exact 2-loop RG invariance check on both axes: mu3 d(V0+V1+V2)/dmu3 = 0
    v = sp.Symbol("v", positive=True)
    for is_higgs, c2_i in [(True, c2_h), (False, c2_s)]:
        subs = {p0: 0, p1: 0, p2: 0, p3: 0, s: 0}
        subs[p0 if is_higgs else s] = v
        # Verify diagonal Hessian
        for a in range(5):
            for b in range(a + 1, 5):
                if sp.simplify(sp.diff(Vpot, fields[a], fields[b]).subs(subs)) != 0:
                    raise ValueError("off-diagonal Hessian entry on axis")
        # dV0/d(ln mu3) = (1/2) * sunset_sign * c2_i * v^2  [in units of 1/(16 pi^2)]
        # dV2/d(ln mu3) = -(1/12) * h_coeff_num * sum g3_{abc}^2
        dV0 = sp.Rational(1, 2) * sunset_sign * c2_i * v ** 2
        g3_sq = sum(
            sp.diff(Vpot, fields[a], fields[b], fields[c]).subs(subs) ** 2
            for a in range(5) for b in range(5) for c in range(5)
        )
        dV2 = -sp.Rational(1, 12) * h_coeff_num * g3_sq
        res = sp.simplify(sp.diff(dV0 + dV2, v))
        if res != 0:
            raise ValueError(f"2-loop RG invariance violated on {'Higgs' if is_higgs else 'Singlet'} axis: {res}")

    # Verify lattice-action kinetic coefficient: 1/2 sum_{mu} (phi_{x+mu}-phi_x)^2 = sum_x (3 phi_x^2 - phi_x . nb_x)
    # 3 spatial dimensions * 2 endpoints = 6, divided by 2 = 3.0 per site
    if sp.Rational(1, 2) * (2 * 3) != 3:
        raise ValueError("lattice kinetic coefficient mismatch")

    return {
        "omega": str(omega),
        "c1_h": str(c1_hh + c1_hs),
        "c1_s": str(c1_sh + c1_ss),
        "c2_h": str(c2_h),
        "c2_s": str(c2_s),
    }


def verify_no_interior_minimum(lh_val: float, ls_val: float, lhs_val: float) -> float:
    """In u=phi^2>=0, v=s^2>=0, Hessian det = (lh*ls - lhs^2)/4 < 0 forbids interior local min."""
    hess = sp.Matrix([[sp.Rational(1, 2) * lh_val, sp.Rational(1, 2) * lhs_val],
                      [sp.Rational(1, 2) * lhs_val, sp.Rational(1, 2) * ls_val]])
    det_val = float(hess.det())
    if det_val >= 0.0:
        raise ValueError(f"interior local minimum not ruled out: det(H_uv) = {det_val:.6e} >= 0")
    return det_val


def verify_theorem1_arb(shards: list[dict], expected_lhs_star_lo: int | None = None) -> dict:
    pi_a = arb.pi()
    v_ew = arb_str_exact(V_EW_STR)
    m_h = arb_str_exact(M_H_STR)
    lh = (m_h * m_h) / (arb(2) * v_ew * v_ew)
    ls = arb_str_exact(LS_STR)
    g = arb_str_exact(G_STR)
    gp = arb_str_exact(GP_STR)
    yt = arb_str_exact(YT_STR)
    tc_tree = arb_str_exact(TC_TREE_STR)
    mu_h_sq = -arb(1) / arb(2) * m_h * m_h
    zeta_lat = arb_str_exact(ZETA_LAT_STR)

    ch0 = (arb(3) * g * g + gp * gp) / arb(16) + yt * yt / arb(4) + lh / arb(2)
    cs0 = ls / arb(4)
    slh = lh.sqrt()
    sls = ls.sqrt()
    lhs_thresh = (lh * ls).sqrt()
    lhs_star = (ch0 / slh - cs0 / sls) / (arb(1) / (arb(3) * sls) - arb(1) / (arb(12) * slh))
    lhs_mh0 = (-mu_h_sq / (tc_tree * tc_tree) - ch0) * arb(12)

    s_lo, s_hi, s_los, s_his = arb_bracket(lhs_star, 6)
    if expected_lhs_star_lo is not None and s_lo != expected_lhs_star_lo:
        raise ValueError(f"lhs_star bracket mismatch: {s_lo} != {expected_lhs_star_lo}")
    _, _, th_los, th_his = arb_bracket(lhs_thresh, 6)
    _, _, mh_los, mh_his = arb_bracket(lhs_mh0, 6)

    # Check interior minimum exclusion for all 4 benchmark couplings
    dets = []
    for lhsv in [0.65, 0.90, 1.20, 1.60]:
        dets.append(verify_no_interior_minimum(LH, LS, lhsv))

    # Sunset sign-error residuals across all 16 tasks:
    # m0^2(buggy) - m0^2(exact) = -(c2 / (16 pi^2)) * (2 ln(6 / aT) + zeta)
    residuals = []
    for sh in shards:
        par = sh["parameters"]
        lhs = arb_str_exact(f"{par['lambda_hs_4d']:.2f}")
        aT = arb(1) / arb([3, 4, 5, 6][sh["task_id"] % 4])
        Tc = arb_str_exact(f"{sh['perturbative_3d_1loop']['T_c_GeV']:.10f}")
        ch = ch0 + lhs / arb(12)
        cs = cs0 + lhs / arb(3)
        mh2_tc = mu_h_sq + ch * tc_tree * tc_tree
        ms2_tc = -(ls / lh).sqrt() * (-mh2_tc)
        mu_s_sq = ms2_tc - cs * tc_tree * tc_tree
        mh2_sim = mu_h_sq + ch * Tc * Tc
        ms2_sim = mu_s_sq + cs * Tc * Tc

        c2h = arb(12) * lh * lh + arb(2) * lhs * lhs
        c2s = arb(6) * ls * ls + arb(8) * lhs * lhs
        factor = (arb(2) * (arb(6) / aT).log() + zeta_lat) / (arb(16) * pi_a * pi_a)
        dmh_T2 = -c2h * factor
        dms_T2 = -c2s * factor
        frac_h = dmh_T2 / ((-mh2_sim) / (Tc * Tc))
        frac_s = dms_T2 / ((-ms2_sim) / (Tc * Tc))
        residuals.append({
            "task_id": sh["task_id"],
            "lhs": float(par["lambda_hs_4d"]),
            "aT": float(par["aT"]),
            "dmh_T2": arb_bracket(dmh_T2, 6),
            "dms_T2": arb_bracket(dms_T2, 6),
            "frac_h_pct": arb_bracket(frac_h * arb(100), 2),
            "frac_s_pct": arb_bracket(frac_s * arb(100), 2),
        })

    return {
        "lhs_thresh": (th_los, th_his),
        "lhs_star": (s_los, s_his),
        "lhs_mh0": (mh_los, mh_his),
        "det_max": max(dets),
        "residuals": residuals,
    }


# ---------------------------------------------------------------------------
# 3. Theorem 2: 2-loop 3D MS-bar vs 1-loop, 4D->3D DR quartic & dim-6
#    matching, and rigorous J_B(y^2) ball-arithmetic bounds
# ---------------------------------------------------------------------------

def verify_theorem2_dr_symbolic(expected_c6_num: int = 1) -> dict:
    p0, s = sp.symbols("p0 s", real=True)
    x0, x1, x2, x3, xs = sp.symbols("x0 x1 x2 x3 xs", real=True)
    mh2, ms2, lh, ls, lhs = sp.symbols("mh2 ms2 lh ls lhs", real=True)
    phi2 = x0 ** 2 + x1 ** 2 + x2 ** 2 + x3 ** 2
    Vpot = (
        sp.Rational(1, 2) * mh2 * phi2
        + sp.Rational(1, 4) * lh * phi2 ** 2
        + sp.Rational(1, 2) * ms2 * xs ** 2
        + sp.Rational(1, 4) * ls * xs ** 4
        + sp.Rational(1, 2) * lhs * phi2 * xs ** 2
    )
    H = sp.Matrix([[sp.diff(Vpot, u, w) for w in (x0, x1, x2, x3, xs)] for u in (x0, x1, x2, x3, xs)])
    H = H.subs({x0: p0, x1: 0, x2: 0, x3: 0, xs: s})
    trM4 = sp.expand((H * H).trace())
    # V_1L_hard = -Lb/(64 pi^2) tr(M^4) => d(lam_i) = -c_i * Lb / (16 pi^2)
    c_lh = sp.simplify(trM4.coeff(p0, 4).coeff(s, 0))
    c_ls = sp.simplify(trM4.coeff(s, 4).coeff(p0, 0))
    c_lhs = sp.simplify(sp.Rational(1, 2) * trM4.coeff(p0, 2).coeff(s, 2))
    if (
        sp.simplify(c_lh - (12 * lh ** 2 + lhs ** 2)) != 0
        or sp.simplify(c_ls - (9 * ls ** 2 + 4 * lhs ** 2)) != 0
        or sp.simplify(c_lhs - lhs * (6 * lh + 3 * ls + 4 * lhs)) != 0
    ):
        raise ValueError("1-loop DR scalar quartic matching mismatch")

    trM6_h = sp.factor((H.subs(s, 0) ** 3).trace().subs({mh2: 0, ms2: 0}))
    trM6_s = sp.factor((H.subs(p0, 0) ** 3).trace().subs({mh2: 0, ms2: 0}))
    if (
        sp.simplify(trM6_h - p0 ** 6 * (30 * lh ** 3 + lhs ** 3)) != 0
        or sp.simplify(trM6_s - s ** 6 * (27 * ls ** 3 + 4 * lhs ** 3)) != 0
    ):
        raise ValueError("tr(M^6) dim-6 coefficient mismatch")

    # Verify Matsubara loop integrals I_k(w) and series coefficients c_k for k=3,4
    p, w = sp.symbols("p w", positive=True)
    I2 = sp.integrate(p ** 2 / (2 * sp.pi ** 2 * (p ** 2 + w ** 2) ** 2), (p, 0, sp.oo))
    I3 = sp.integrate(p ** 2 / (2 * sp.pi ** 2 * (p ** 2 + w ** 2) ** 3), (p, 0, sp.oo))
    I4 = sp.integrate(p ** 2 / (2 * sp.pi ** 2 * (p ** 2 + w ** 2) ** 4), (p, 0, sp.oo))
    assert sp.simplify(I2 - 1 / (8 * sp.pi * w)) == 0
    assert sp.simplify(I3 - 1 / (32 * sp.pi * w ** 3)) == 0
    assert sp.simplify(I4 - 1 / (64 * sp.pi * w ** 5)) == 0

    k = sp.Symbol("k", integer=True, positive=True)
    c3 = sp.simplify(2 * sp.pi ** sp.Rational(7, 2) * sp.gamma(sp.Rational(3, 2)) / (sp.factorial(3) * (4 * sp.pi ** 2) ** 3))
    c4 = sp.simplify(-2 * sp.pi ** sp.Rational(7, 2) * sp.gamma(sp.Rational(5, 2)) / (sp.factorial(4) * (4 * sp.pi ** 2) ** 4))
    if sp.simplify(c3 - expected_c6_num / (384 * sp.pi ** 2)) != 0:
        raise ValueError(f"J_B dim-6 coefficient mismatch: {c3}")
    if sp.simplify(c4 + 1 / (4096 * sp.pi ** 4)) != 0:
        raise ValueError(f"J_B dim-8 coefficient mismatch: {c4}")

    # Ratio test limit as k -> oo
    ratio_poly = (k - sp.Rational(3, 2)) / (k + 1)
    assert sp.limit(ratio_poly, k, sp.oo) == 1
    # Therefore lim |c_{k+1}/c_k| * y^2 = y^2 / (4 pi^2) => radius |y| = 2*pi

    return {
        "c_lh": str(c_lh),
        "c_ls": str(c_ls),
        "c_lhs": str(c_lhs),
        "c3": str(c3),
        "c4": str(c4),
    }


def verify_jb_rigorous_arb() -> list[dict]:
    """Rigorous ball-arithmetic enclosures of J_B(y^2) - J_B(0) vs ht4 and ht6."""
    pi_a = arb.pi()
    ge_a = arb.const_euler()
    z3_a = arb(3).zeta()
    z5_a = arb(5).zeta()
    a_b = arb(16) * pi_a * pi_a * (arb(3) / arb(2) - arb(2) * ge_a).exp()
    jb0 = -(pi_a ** 4) / arb(45)
    c3 = z3_a / (arb(384) * pi_a * pi_a)
    c4 = z5_a / (arb(4096) * pi_a ** 4)

    R = arb(45)
    tail_mag = arb(2) * (R * R + arb(2) * R + arb(2)) * (-R).exp()
    tail_ball = arb(-tail_mag / arb(2), (tail_mag / arb(2)).upper())  # strictly encloses [-tail_mag, 0]

    rows = []
    for y_str in ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.75", "4.0"]:
        y = arb_str_exact(y_str)
        y2 = y * y
        y2_c = acb(y2)

        def integrand(x, _):
            r = (x * x + y2_c).sqrt()
            return x * x * (1 - (-r).exp()).log()

        jb_int = acb.integral(integrand, acb(0), acb(R), rel_tol=1e-18).real
        jb_ex = jb_int + tail_ball
        ex_diff = jb_ex - jb0
        ht4_diff = (pi_a * pi_a / arb(12)) * y2 - (pi_a / arb(6)) * (y ** 3) - (y2 * y2 / arb(32)) * (y2 / a_b).log()
        ht6_diff = ht4_diff + c3 * (y ** 6)
        r4 = ex_diff - ht4_diff
        r6 = ex_diff - ht6_diff
        r4_ub = c3 * (y ** 6)
        r6_lb = -c4 * (y ** 8)
        # Rigorous Leibniz alternating-series bounds verified in ball arithmetic!
        if not (bool(arb(0) <= r4) and bool(r4 <= r4_ub)):
            raise ValueError(f"Leibniz R4 bound failed at y={y_str}: r4={r4}, ub={r4_ub}")
        if not (bool(r6_lb <= r6) and bool(r6 <= arb(0))):
            raise ValueError(f"Leibniz R6 bound failed at y={y_str}: r6={r6}, lb={r6_lb}")
        rows.append({
            "y": y_str,
            "y_over_2pi": arb_bracket(y / (arb(2) * pi_a), 4),
            "r4_pct": arb_bracket(r4 / ex_diff * arb(100), 2),
            "r6_pct": arb_bracket(r6 / ex_diff * arb(100), 2),
            "r4_ub": arb_bracket(r4_ub, 6),
            "r6_lb": arb_bracket(r6_lb, 6),
        })
    return rows


def make_bp(lhs: float) -> dict:
    c_h = (3.0 * G_SU2 * G_SU2 + GP_U1 * GP_U1) / 16.0 + 0.25 * Y_TOP * Y_TOP + 0.5 * LH + lhs / 12.0
    c_s = 0.25 * LS + lhs / 3.0
    mh2_tc = MU_H_SQ + c_h * TC_TREE * TC_TREE
    ms2_tc = -math.sqrt(LS / LH) * (-mh2_tc)
    mu_s_sq = ms2_tc - c_s * TC_TREE * TC_TREE
    return {"lh": LH, "ls": LS, "lhs": lhs, "mu_h_sq": MU_H_SQ, "mu_s_sq": mu_s_sq, "c_h": c_h, "c_s": c_s}


def _I_ms(m2: float) -> float:
    return -math.sqrt(m2) / (4.0 * PI) if m2 > 0.0 else 0.0


def _H_ms(m1_2: float, m2_2: float, m3_2: float, mu3: float) -> float:
    s = (
        (math.sqrt(m1_2) if m1_2 > 0.0 else 0.0)
        + (math.sqrt(m2_2) if m2_2 > 0.0 else 0.0)
        + (math.sqrt(m3_2) if m3_2 > 0.0 else 0.0)
    )
    return (math.log(mu3 / s) + 0.5) / (16.0 * PI * PI) if s > 0.0 else 0.0


def V3_axis(
    bp: dict,
    T: float,
    x: float,
    axis: str,
    order: int,
    mu3_ratio: float = 1.0,
    include_dim6: bool = False,
    include_1loop_lam: bool = False,
    mu4_ratio: float = 2.0 * PI,
) -> float:
    mu3 = mu3_ratio * T
    lh3 = bp["lh"] * T
    ls3 = bp["ls"] * T
    lhs3 = bp["lhs"] * T
    if include_1loop_lam:
        Lb = 2.0 * math.log(mu4_ratio / CB_ROOT)
        lh3 -= (12.0 * bp["lh"] ** 2 + bp["lhs"] ** 2) * T * Lb / (16.0 * PI * PI)
        ls3 -= (9.0 * bp["ls"] ** 2 + 4.0 * bp["lhs"] ** 2) * T * Lb / (16.0 * PI * PI)
        lhs3 -= bp["lhs"] * (6.0 * bp["lh"] + 3.0 * bp["ls"] + 4.0 * bp["lhs"]) * T * Lb / (16.0 * PI * PI)
    c2_h = 12.0 * lh3 * lh3 + 2.0 * lhs3 * lhs3
    c2_s = 6.0 * ls3 * ls3 + 8.0 * lhs3 * lhs3
    mh3_sq = bp["mu_h_sq"] + bp["c_h"] * T * T
    ms3_sq = bp["mu_s_sq"] + bp["c_s"] * T * T
    if order >= 2:
        mh3_sq += (c2_h / (16.0 * PI * PI)) * math.log(mu3 / T)
        ms3_sq += (c2_s / (16.0 * PI * PI)) * math.log(mu3 / T)

    if axis == "h":
        V0 = 0.5 * mh3_sq * x * x + 0.25 * lh3 * x ** 4
        m2 = [
            mh3_sq + 3.0 * lh3 * x * x,
            mh3_sq + lh3 * x * x,
            mh3_sq + lh3 * x * x,
            mh3_sq + lh3 * x * x,
            ms3_sq + lhs3 * x * x,
        ]
        if include_dim6:
            V0 += (ZETA3 / (768.0 * PI ** 4)) * (30.0 * bp["lh"] ** 3 + bp["lhs"] ** 3) * (x ** 6)
        if order == 0:
            return V0
        V1 = -sum((mm ** 1.5) / (12.0 * PI) for mm in m2 if mm > 0.0)
        if order == 1:
            return V0 + V1
        I = [_I_ms(mm) for mm in m2]
        V2_fig8 = 0.0
        for a in range(5):
            for b in range(5):
                if a == b:
                    gab = 6.0 * lh3 if a < 4 else 6.0 * ls3
                elif a < 4 and b < 4:
                    gab = 2.0 * lh3
                else:
                    gab = 2.0 * lhs3
                V2_fig8 += 0.125 * gab * I[a] * I[b]
        V2_sun = -(1.0 / 12.0) * (
            (6.0 * lh3 * x) ** 2 * _H_ms(m2[0], m2[0], m2[0], mu3)
            + 9.0 * (2.0 * lh3 * x) ** 2 * _H_ms(m2[0], m2[1], m2[1], mu3)
            + 3.0 * (2.0 * lhs3 * x) ** 2 * _H_ms(m2[0], m2[4], m2[4], mu3)
        )
        return V0 + V1 + V2_fig8 + V2_sun

    V0 = 0.5 * ms3_sq * x * x + 0.25 * ls3 * x ** 4
    m2 = [ms3_sq + 3.0 * ls3 * x * x] + [mh3_sq + lhs3 * x * x] * 4
    if include_dim6:
        V0 += (ZETA3 / (768.0 * PI ** 4)) * (27.0 * bp["ls"] ** 3 + 4.0 * bp["lhs"] ** 3) * (x ** 6)
    if order == 0:
        return V0
    V1 = -sum((mm ** 1.5) / (12.0 * PI) for mm in m2 if mm > 0.0)
    if order == 1:
        return V0 + V1
    I = [_I_ms(mm) for mm in m2]
    V2_fig8 = 0.0
    for a in range(5):
        for b in range(5):
            if a == b:
                gab = 6.0 * ls3 if a == 0 else 6.0 * lh3
            elif a > 0 and b > 0:
                gab = 2.0 * lh3
            else:
                gab = 2.0 * lhs3
            V2_fig8 += 0.125 * gab * I[a] * I[b]
    V2_sun = -(1.0 / 12.0) * (
        (6.0 * ls3 * x) ** 2 * _H_ms(m2[0], m2[0], m2[0], mu3)
        + 12.0 * (2.0 * lhs3 * x) ** 2 * _H_ms(m2[0], m2[1], m2[1], mu3)
    )
    return V0 + V1 + V2_fig8 + V2_sun


def solve_tc_3d(
    bp: dict,
    order: int,
    mu3_ratio: float = 1.0,
    include_dim6: bool = False,
    include_1loop_lam: bool = False,
    dt_frac: float = 0.001,
    scan_range: tuple[float, float] = (55.0, 105.0),
) -> dict:
    def axis_min(T: float, axis: str) -> tuple[float, float]:
        m2 = (bp["mu_h_sq"] + bp["c_h"] * T * T) if axis == "h" else (bp["mu_s_sq"] + bp["c_s"] * T * T)
        lam = (bp["lh"] if axis == "h" else bp["ls"]) * T
        hi = 2.5 * math.sqrt(max(1.0, -m2) / lam)
        xs = np.linspace(0.0, hi, 120)
        vs = [V3_axis(bp, T, float(xv), axis, order, mu3_ratio, include_dim6, include_1loop_lam) for xv in xs]
        idx = int(np.argmin(vs))
        a = float(xs[max(0, idx - 2)])
        b = float(xs[min(len(xs) - 1, idx + 2)])
        res = minimize_scalar(
            lambda xv: V3_axis(bp, T, xv, axis, order, mu3_ratio, include_dim6, include_1loop_lam),
            bounds=(a, b),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return float(res.x), float(res.fun)

    def dv(T: float) -> float:
        return axis_min(T, "h")[1] - axis_min(T, "s")[1]

    # Coarse scan on 55..105 GeV (16 points), guaranteed sign change for all 6 couplings
    Ts = np.linspace(scan_range[0], scan_range[1], 16)
    fs = [dv(float(T)) for T in Ts]
    bracket = None
    for i in range(len(Ts) - 1):
        if fs[i] * fs[i + 1] <= 0.0:
            bracket = (float(Ts[i]), float(Ts[i + 1]))
            break
    if bracket is None:
        raise ValueError(f"no coexistence bracket for lhs={bp['lhs']}, order={order}")
    Tc = float(brentq(dv, bracket[0], bracket[1], xtol=1e-9))
    pm, _ = axis_min(Tc, "h")
    sm, _ = axis_min(Tc, "s")
    dT = dt_frac * Tc
    # Physical sign: below Tc, Higgs favored (dv<0); above Tc, Singlet favored (dv>0) => L = +Tc^2 * d(V_h - V_s)/dT > 0
    L_T4 = ((dv(Tc + dT) - dv(Tc - dT)) / (2.0 * dT)) / (Tc * Tc)
    rho_r = (PI * PI / 30.0) * G_STAR
    alpha_th = L_T4 / (4.0 * rho_r)
    return {"Tc": Tc, "phi_T": pm / math.sqrt(Tc), "s_T": sm / math.sqrt(Tc), "L_T4": L_T4, "alpha_th": alpha_th}


def verify_theorem2_pert_table() -> list[dict]:
    rows = []
    for lhs in [0.30, 0.45, 0.65, 0.90, 1.20, 1.60]:
        bp = make_bp(lhs)
        r0 = solve_tc_3d(bp, 0)
        r1 = solve_tc_3d(bp, 1)
        r2 = solve_tc_3d(bp, 2, 1.0)
        r2_lo = solve_tc_3d(bp, 2, 0.5)
        r2_hi = solve_tc_3d(bp, 2, 2.0)
        r2_d6 = solve_tc_3d(bp, 2, 1.0, include_dim6=True)
        r2_l1 = solve_tc_3d(bp, 2, 1.0, include_1loop_lam=True)
        if not (r0["L_T4"] > 0 and r1["L_T4"] > 0 and r2["L_T4"] > 0):
            raise ValueError("non-positive physical latent heat")
        rows.append({
            "lhs": lhs,
            "Tc_tree": r0["Tc"],
            "Tc_1L": r1["Tc"],
            "Tc_2L": r2["Tc"],
            "L_tree": r0["L_T4"],
            "L_1L": r1["L_T4"],
            "L_2L": r2["L_T4"],
            "alpha_th_2L": r2["alpha_th"],
            "err_Tc_pct": (r1["Tc"] - r2["Tc"]) / r2["Tc"] * 100.0,
            "err_L_pct": (r1["L_T4"] - r2["L_T4"]) / r2["L_T4"] * 100.0,
            "mu3_band_pct": abs(r2_hi["L_T4"] - r2_lo["L_T4"]) / r2["L_T4"] * 100.0,
            "dim6_shift_pct": (r2_d6["L_T4"] - r2["L_T4"]) / r2["L_T4"] * 100.0,
            "lam1L_shift_pct": (r2_l1["L_T4"] - r2["L_T4"]) / r2["L_T4"] * 100.0,
            "phi_T_2L": r2["phi_T"],
            "ms_H_over_T": math.sqrt(max(0.0, (bp["mu_s_sq"] + bp["c_s"] * r2["Tc"] ** 2) / r2["Tc"] ** 2 + lhs * r2["phi_T"] ** 2)),
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Theorem 3: Convention ratios & thin-wall GW error amplification
# ---------------------------------------------------------------------------

def verify_theorem3_sensitivities(alpha_code_over_theta_num: int = 4, alpha_code_over_theta_den: int = 3) -> dict:
    sig, L, Ss, eta = sp.symbols("sig L Ss eta", positive=True)
    eta_expr = sp.sqrt(16 * sp.pi * sig ** 3 / (3 * Ss * L ** 2))
    dln_eta_dsig = sp.simplify(sig * sp.diff(sp.log(eta_expr), sig))
    dln_eta_dL = sp.simplify(L * sp.diff(sp.log(eta_expr), L))
    dln_eta_dS = sp.simplify(Ss * sp.diff(sp.log(eta_expr), Ss))
    if (dln_eta_dsig, dln_eta_dL, dln_eta_dS) != (sp.Rational(3, 2), sp.Integer(-1), sp.Rational(-1, 2)):
        raise ValueError("thin-wall eta sensitivity mismatch")

    bH_expr = 2 * Ss * (1 - eta) / eta
    dln_bH_deta = sp.simplify(eta * sp.diff(sp.log(bH_expr), eta))
    if sp.simplify(dln_bH_deta + 1 / (1 - eta)) != 0:
        raise ValueError("thin-wall beta/H sensitivity mismatch")

    # Alpha convention ratios at Tc (Delta p = 0, w_r = 4/3 rho_r)
    L_sym, rho_r = sp.symbols("L rho_r", positive=True)
    a_theta = L_sym / (4 * rho_r)
    a_w = L_sym / (sp.Rational(4, 3) * rho_r)
    a_e = L_sym / rho_r
    a_code = L_sym / (3 * rho_r)
    if (
        sp.simplify(a_w / a_theta) != 3
        or sp.simplify(a_e / a_theta) != 4
        or sp.simplify(a_code / a_theta - sp.Rational(alpha_code_over_theta_num, alpha_code_over_theta_den)) != 0
    ):
        raise ValueError("alpha convention ratio mismatch")

    # 80-dps arb brackets for 1L-vs-2L GW amplitude factor at lhs=1.60
    # Using Omega_sw h^2 ~ (kappa_sw * alpha / (1 + alpha))^2 with ultra-relativistic detonation fit
    # kappa_D = alpha/(0.73 + 0.083 sqrt(alpha) + alpha) (Espinosa et al. 2010, arXiv:1004.4187)
    def kappa_det(a: arb) -> arb:
        return a / (arb_str_exact("0.73") + arb_str_exact("0.083") * a.sqrt() + a)

    # Check exact 10% sigma shift -> Gamma ratio at S* = 140
    gamma_ratio = (arb(140) * arb_str_exact("0.30")).exp()
    _, _, gr_lo, gr_hi = arb_bracket(gamma_ratio / (arb(10) ** 18), 3)

    # Compute alpha_th(1L) / alpha_th(2L) using exact arb ratios of printed-precision values
    bp16 = make_bp(1.60)
    r1 = solve_tc_3d(bp16, 1)
    r2 = solve_tc_3d(bp16, 2, 1.0)
    a1 = arb_str_exact(f"{r1['alpha_th']:.12f}")
    a2 = arb_str_exact(f"{r2['alpha_th']:.12f}")
    gw_alpha2 = (a1 / a2) ** 2
    gw_det = ((kappa_det(a1) * a1 / (arb(1) + a1)) / (kappa_det(a2) * a2 / (arb(1) + a2))) ** 2
    _, _, gw2_lo, gw2_hi = arb_bracket(gw_alpha2, 2)
    _, _, gwdet_lo, gwdet_hi = arb_bracket(gw_det, 2)

    return {
        "alpha_code_over_theta": f"{alpha_code_over_theta_num}/{alpha_code_over_theta_den}",
        "dln_eta_dsig": str(dln_eta_dsig),
        "gamma_10pct_sigma_e18": (gr_lo, gr_hi),
        "gw_1L_over_2L_a2_lhs160": (gw2_lo, gw2_hi),
        "gw_1L_over_2L_det_lhs160": (gwdet_lo, gwdet_hi),
    }


# ---------------------------------------------------------------------------
# 5. Theorem 4: Deterministic detailed-balance defect proof & 16-shard audit
# ---------------------------------------------------------------------------

def verify_detailed_balance_kernel(use_buggy_new_p2: bool = True, require_zero_residual: bool = False) -> dict:
    """Exact discrete finite-state transition matrix check of solve.cpp line 529.

    State space: (phi, s) on {-1.5, -0.5, +0.5, +1.5}^2 (16 states), symmetric
    nearest-neighbor proposals (step = 1.0, stay/move equal probabilities at
    interior; reflected boundary for exact symmetric proposal q(x->x')=q(x'->x)).
    """
    vals = [-1.5, -0.5, 0.5, 1.5]
    n = len(vals)
    states = [(i, j) for i in range(n) for j in range(n)]
    S = len(states)
    mh2, ms2, lh, ls, lhs = -0.5, -0.5, 0.5, 0.5, 1.6

    def action(p: float, sv: float) -> float:
        p2, s2 = p * p, sv * sv
        return 0.5 * mh2 * p2 + 0.25 * lh * p2 * p2 + 0.5 * ms2 * s2 + 0.25 * ls * s2 * s2 + 0.5 * lhs * p2 * s2

    pi = np.array([math.exp(-action(vals[i], vals[j])) for i, j in states], dtype=float)
    pi /= pi.sum()

    def idx_of(i: int, j: int) -> int:
        return i * n + j

    def propose_1d(k: int) -> list[tuple[int, float]]:
        # Symmetric proposal: pick -1 or +1 with prob 1/2; reflect/stay if out of bounds
        out = []
        for dk in (-1, 1):
            nk = k + dk
            if 0 <= nk < n:
                out.append((nk, 0.5))
            else:
                out.append((k, 0.5))
        return out

    # Sequential kernel K = K_s(conditional on phi_prop vs phi_cur) * K_phi
    K = np.zeros((S, S), dtype=float)
    for idx_in, (i, j) in enumerate(states):
        p_old, s_old = vals[i], vals[j]
        for ni, q_p in propose_1d(i):
            p_new = vals[ni]
            dSp = action(p_new, s_old) - action(p_old, s_old)
            acc_p = 1.0 if dSp <= 0.0 else math.exp(-dSp)
            # Branch 1: Higgs accepted (cur_p = p_new, new_p = p_new)
            for nj, q_s in propose_1d(j):
                s_new = vals[nj]
                dSs_acc = action(p_new, s_new) - action(p_new, s_old)
                acc_s = 1.0 if dSs_acc <= 0.0 else math.exp(-dSs_acc)
                K[idx_in, idx_of(ni, nj)] += q_p * acc_p * q_s * acc_s
                K[idx_in, idx_of(ni, j)] += q_p * acc_p * q_s * (1.0 - acc_s)
            # Branch 2: Higgs rejected (cur_p = p_old, trial new_p = p_new!)
            p_for_s = p_new if use_buggy_new_p2 else p_old
            for nj, q_s in propose_1d(j):
                s_new = vals[nj]
                dSs_rej = action(p_for_s, s_new) - action(p_for_s, s_old)
                acc_s = 1.0 if dSs_rej <= 0.0 else math.exp(-dSs_rej)
                K[idx_in, idx_of(i, nj)] += q_p * (1.0 - acc_p) * q_s * acc_s
                K[idx_in, idx_of(i, j)] += q_p * (1.0 - acc_p) * q_s * (1.0 - acc_s)

    if not np.allclose(K.sum(axis=1), 1.0, atol=1e-14):
        raise ValueError("transition matrix is not row-stochastic")

    # Stationarity residual ||pi^T K - pi^T||_inf
    stat_res = float(np.max(np.abs(pi @ K - pi)))
    # Exact stationary distribution via power iteration
    dist = pi.copy()
    for _ in range(400):
        dist = dist @ K
    p2_vec = np.array([vals[i] ** 2 for i, _ in states])
    s2_vec = np.array([vals[j] ** 2 for _, j in states])
    ex_s2 = float(pi @ s2_vec)
    st_s2 = float(dist @ s2_vec)
    ex_p2 = float(pi @ p2_vec)
    st_p2 = float(dist @ p2_vec)

    if require_zero_residual and stat_res > 1e-13:
        raise ValueError(f"detailed-balance / stationarity violated: residual={stat_res:.3e}")

    return {
        "stat_res": stat_res,
        "bias_s2_pct": (st_s2 - ex_s2) / ex_s2 * 100.0,
        "bias_p2_pct": (st_p2 - ex_p2) / ex_p2 * 100.0,
    }


def _solve_cpp_sigma_1loop(bp: dict, T: float, pm: float, sm: float, Veq: float) -> float:
    def V1(phi: float, sv: float) -> float:
        mh2 = bp["mu_h_sq"] + bp["c_h"] * T * T
        ms2 = bp["mu_s_sq"] + bp["c_s"] * T * T
        lh3, ls3, lhs3 = bp["lh"] * T, bp["ls"] * T, bp["lhs"] * T
        p2, s2 = phi * phi, sv * sv
        V0 = 0.5 * mh2 * p2 + 0.25 * lh3 * p2 * p2 + 0.5 * ms2 * s2 + 0.25 * ls3 * s2 * s2 + 0.5 * lhs3 * p2 * s2
        cw = lambda m2: -(m2 ** 1.5) / (12.0 * PI) if m2 > 0.0 else 0.0
        A = mh2 + 3.0 * lh3 * p2 + lhs3 * s2
        B = ms2 + 3.0 * ls3 * s2 + lhs3 * p2
        C = 2.0 * lhs3 * phi * sv
        disc = math.sqrt((A - B) ** 2 + 4.0 * C * C)
        return V0 + 3.0 * cw(mh2 + lh3 * p2 + lhs3 * s2) + cw(0.5 * (A + B + disc)) + cw(0.5 * (A + B - disc))

    best = float("inf")
    n_th = 400
    for ir in range(21):
        ar = 0.35 + 0.05 * ir
        sig = 0.0
        pp, ps = pm, 0.0
        for i in range(1, n_th + 1):
            th = (0.5 * PI) * (i / n_th)
            r = 1.0 + (ar - 1.0) * math.sin(2.0 * th)
            ph, sv = pm * r * math.cos(th), sm * r * math.sin(th)
            ds = math.hypot(ph - pp, sv - ps)
            dV = max(0.0, V1(0.5 * (ph + pp), 0.5 * (sv + ps)) - Veq)
            sig += math.sqrt(2.0 * dV) * ds
            pp, ps = ph, sv
        if 0.0 < sig < best:
            best = sig
    return best


def verify_all_shards(shards: list[dict]) -> dict:
    if len(shards) != 16:
        raise ValueError(f"expected 16 shards, got {len(shards)}")

    max_param_err = 0.0
    max_pert_err = 0.0
    rt_zero = 0
    fallback_ids = []
    barrier_zero_ids = []
    inv_dos_ids = []
    pert_tn_zero = 0
    lat_tn_pos = []
    acc_min, acc_max = 1.0, 0.0
    min_s3_by_lhs = {}

    for sh in shards:
        tid = sh["task_id"]
        par = sh["parameters"]
        pt = sh["perturbative_3d_1loop"]
        lt = sh["lattice_3d_nonperturbative"]
        bp = make_bp(par["lambda_hs_4d"])

        # Exact parameter verification
        ms_phys = math.sqrt(max(0.0, bp["mu_s_sq"] + par["lambda_hs_4d"] * V_EW * V_EW))
        ew_ratio = ((MU_H_SQ ** 2) / LH) / ((bp["mu_s_sq"] ** 2) / LS)
        checks = [
            (par["lambda_h_4d"], LH),
            (par["mu_h_sq"], MU_H_SQ),
            (par["mu_s_sq"], bp["mu_s_sq"]),
            (par["c_h"], bp["c_h"]),
            (par["c_s"], bp["c_s"]),
            (par["m_s_phys_T0_GeV"], ms_phys),
            (par["EW_global_min_ratio"], ew_ratio),
        ]
        for got, exp in checks:
            err = abs(got - exp) / max(1.0, abs(exp))
            max_param_err = max(max_param_err, err)
            if err > 1e-8:
                raise ValueError(f"shard {tid} parameter mismatch: {got} vs {exp}")

        # Exact 1-loop baseline reproduction (once per coupling, checked on every shard)
        lhs_key = round(par["lambda_hs_4d"], 2)
        if lhs_key not in min_s3_by_lhs:
            r1 = solve_tc_3d(bp, 1, dt_frac=0.002)
            Tc = r1["Tc"]
            pm = r1["phi_T"] * math.sqrt(Tc)
            sm = r1["s_T"] * math.sqrt(Tc)
            Veq = V3_axis(bp, Tc, pm, "h", 1)
            sig3 = _solve_cpp_sigma_1loop(bp, Tc, pm, sm, Veq)
            sig_T3 = sig3 / (Tc * Tc)
            alpha_code = r1["L_T4"] / (3.0 * (PI * PI / 30.0) * G_STAR)
            # Check min(S3/T) over solve.cpp scan window [0.445 Tc, 0.995 Tc]
            min_s3 = float("inf")
            for i in range(1, 121):
                T = Tc * (0.995 - 0.55 * (i / 120.0))
                mh2 = bp["mu_h_sq"] + bp["c_h"] * T * T
                ms2 = bp["mu_s_sq"] + bp["c_s"] * T * T
                hi_h = 2.5 * math.sqrt(max(1.0, -mh2) / (bp["lh"] * T))
                hi_s = 2.5 * math.sqrt(max(1.0, -ms2) / (bp["ls"] * T))
                rh = minimize_scalar(lambda x: V3_axis(bp, T, x, "h", 1), bounds=(0.0, hi_h), method="bounded")
                rs = minimize_scalar(lambda x: V3_axis(bp, T, x, "s", 1), bounds=(0.0, hi_s), method="bounded")
                dv = rh.fun - rs.fun
                if dv < 0.0:
                    sg = _solve_cpp_sigma_1loop(bp, T, rh.x, rs.x, 0.5 * (rh.fun + rs.fun))
                    s3t = 16.0 * PI * (sg ** 3) / (3.0 * dv * dv)
                    if s3t < min_s3:
                        min_s3 = s3t
            min_s3_by_lhs[lhs_key] = (r1, sig_T3, alpha_code, min_s3)

        r1, sig_T3, alpha_code, min_s3 = min_s3_by_lhs[lhs_key]
        for got, exp in [
            (pt["T_c_GeV"], r1["Tc"]),
            (pt["phi_c_over_T"], r1["phi_T"]),
            (pt["s_c_over_T"], r1["s_T"]),
            (pt["latent_heat_over_T4"], r1["L_T4"]),
            (pt["alpha_Tc"], alpha_code),
            (pt["sigma_over_T3"], sig_T3),
        ]:
            err = abs(got - exp) / max(1.0, abs(exp))
            max_pert_err = max(max_pert_err, err)
            if err > 1e-7:
                raise ValueError(f"shard {tid} 1-loop mismatch: {got} vs {exp}")

        # Audit anomaly flags
        if lt["total_round_trips"] == 0:
            rt_zero += 1
        if lt["T_c_GeV"] == lt["T_sim_GeV"] and lt["T_c_err"] < 1e-12:
            fallback_ids.append(tid)
        if lt["barrier_log"] == 0.0 and lt["sigma_over_T3"] == 0.0:
            barrier_zero_ids.append(tid)
        if lt["dOh_over_V"] > 0.0 and lt["dOs_over_V"] > 0.0:
            inv_dos_ids.append(tid)
        if pt["T_n_GeV"] == 0.0:
            pert_tn_zero += 1
        if lt["T_n_GeV"] > 0.0:
            lat_tn_pos.append((tid, lt["T_n_GeV"], lt["T_c_GeV"], lt["T_c_err"]))
        acc_min = min(acc_min, lt["mean_acceptance"])
        acc_max = max(acc_max, lt["mean_acceptance"])

    # Exact ULP fallback error identity on task 2 (87.55692288)
    ulp_pred = math.sqrt(15.0 / 16.0) * 4.0 * math.ulp(87.55692288)
    ulp_got = shards[2]["lattice_3d_nonperturbative"]["T_c_err"]
    if abs(ulp_got - ulp_pred) > 1e-19:
        raise ValueError(f"ULP noise identity mismatch: {ulp_got} vs {ulp_pred}")

    # UV-tadpole clamping check on task 3 (lhs=0.65, aT=1/6)
    s3 = shards[3]
    Tc3 = s3["perturbative_3d_1loop"]["T_c_GeV"]
    aT3 = s3["parameters"]["aT"]
    bp065 = make_bp(0.65)
    phi0_sq_3 = aT3 * (-(bp065["mu_h_sq"] + bp065["c_h"] * Tc3 ** 2)) / (LH * Tc3 ** 2)
    s0_sq_3 = aT3 * (-(bp065["mu_s_sq"] + bp065["c_s"] * Tc3 ** 2)) / (LS * Tc3 ** 2)
    uv_shift_3 = (4.0 * SIGMA_WATSON / (4.0 * PI)) / phi0_sq_3 - (SIGMA_WATSON / (4.0 * PI)) / s0_sq_3
    m_h_exp_3 = 1.0 + uv_shift_3
    if not (m_h_exp_3 > 1.6):
        raise ValueError("expected task 3 Higgs order parameter to exceed muca.m_max=1.6")

    return {
        "max_param_err": max_param_err,
        "max_pert_err": max_pert_err,
        "rt_zero": rt_zero,
        "fallback_ids": fallback_ids,
        "barrier_zero_ids": barrier_zero_ids,
        "inv_dos_ids": inv_dos_ids,
        "pert_tn_zero": pert_tn_zero,
        "lat_tn_pos": lat_tn_pos,
        "acc_range": (acc_min, acc_max),
        "ulp_pred": ulp_pred,
        "task3_M_H_exp": m_h_exp_3,
        "min_s3_by_lhs": {k: v[3] for k, v in sorted(min_s3_by_lhs.items())},
    }


FIXED_CPP_SHA256 = "e79a38665032a2a9732775b8ac60f31ab51a80287a4d6ee568e9c936ee2b6d99"
FIXED_CPP_BYTES = 54151
FIXED_JSON_SHA256 = "9c16fd553931599758605c7c77473cedfa59276ac3ce597f17e568e201e28811"
FIXED_JSON_BYTES = 13164


# ---------------------------------------------------------------------------
# 6. Fixed solver (solve_fixed.cpp) & controlled nucleating benchmark check
# ---------------------------------------------------------------------------

def _make_bp_gen(lhs: float, ls: float, tc_tree: float) -> dict:
    c_h = (3.0 * G_SU2 * G_SU2 + GP_U1 * GP_U1) / 16.0 + 0.25 * Y_TOP * Y_TOP + 0.5 * LH + lhs / 12.0
    c_s = 0.25 * ls + lhs / 3.0
    mh2_tc = MU_H_SQ + c_h * tc_tree * tc_tree
    ms2_tc = -math.sqrt(ls / LH) * (-mh2_tc)
    mu_s_sq = ms2_tc - c_s * tc_tree * tc_tree
    return {"lh": LH, "ls": ls, "lhs": lhs, "mu_h_sq": MU_H_SQ, "mu_s_sq": mu_s_sq, "c_h": c_h, "c_s": c_s}


def verify_fixed_solver(
    root: Path = ROOT,
    override_data: dict | None = None,
    override_cpp_text: str | None = None,
) -> dict:
    cpp_path = root / "solve_fixed.cpp"
    json_path = root / "data_fixed" / "benchmark_results.json"
    if override_cpp_text is None:
        cpp_bytes = cpp_path.read_bytes()
        if hashlib.sha256(cpp_bytes).hexdigest() != FIXED_CPP_SHA256 or len(cpp_bytes) != FIXED_CPP_BYTES:
            raise ValueError("solve_fixed.cpp SHA-256 or byte length mismatch")
        cpp_text = cpp_bytes.decode("utf-8")
    else:
        cpp_text = override_cpp_text

    # Confirm all critical bug fixes are present in solve_fixed.cpp
    for needle, desc in [
        ("const double p2s = buggy_new_p2 ? np2s : cur_p2;", "cur_p2 detailed-balance fix"),
        ("std::log(6.0 / (a_fixed * T)) + ZETA_LAT", "positive sunset + zeta fix"),
        ("0.5 * pc.dm_h_hat_sq_dT * dOh", "5-term Clausius-Clapeyron latent heat"),
        ("if (!out.bracket_found) return out;", "no silent T_c fallback"),
    ]:
        if needle not in cpp_text:
            raise ValueError(f"solve_fixed.cpp missing required fix: {desc}")

    if override_data is None:
        jbytes = json_path.read_bytes()
        if hashlib.sha256(jbytes).hexdigest() != FIXED_JSON_SHA256 or len(jbytes) != FIXED_JSON_BYTES:
            raise ValueError("data_fixed/benchmark_results.json SHA-256 or byte length mismatch")
        data = json.loads(jbytes.decode("utf-8"))
    else:
        data = override_data

    # Verify DB-16 and task-15 mass residual reported by solve_fixed.cpp
    db_bug = verify_detailed_balance_kernel(use_buggy_new_p2=True, require_zero_residual=False)
    db_fix = verify_detailed_balance_kernel(use_buggy_new_p2=False, require_zero_residual=True)
    if abs(data["db_16state"]["buggy_stat_res"] - db_bug["stat_res"]) > 1e-8:
        raise ValueError("solve_fixed DB-16 buggy residual mismatch")
    if data["db_16state"]["fixed_stat_res"] > 1e-13 or abs(data["db_16state"]["fixed_stat_res"] - db_fix["stat_res"]) > 1e-14:
        raise ValueError("solve_fixed DB-16 fixed residual mismatch")

    runs = data["runs"]
    if len(runs) != 7:
        raise ValueError(f"expected 7 benchmark runs, got {len(runs)}")

    # Independently check 1L & 2L perturbative predictions for lhs=0.45, ls=0.50, Tct=115
    bp = _make_bp_gen(0.45, 0.50, 115.0)
    r1 = solve_tc_3d(bp, 1, scan_range=(85.0, 130.0))
    r2 = solve_tc_3d(bp, 2, 1.0, scan_range=(85.0, 130.0))
    p1_j, p2_j = runs[0]["pert_1L"], runs[0]["pert_2L"]
    for got, exp, lbl in [
        (p1_j["T_c_GeV"], r1["Tc"], "Tc_1L"),
        (p1_j["L_over_T4"], r1["L_T4"], "L_1L"),
        (p2_j["T_c_GeV"], r2["Tc"], "Tc_2L"),
        (p2_j["L_over_T4"], r2["L_T4"], "L_2L"),
    ]:
        if abs(got - exp) / max(1.0, abs(exp)) > 1e-5:
            raise ValueError(f"fixed benchmark {lbl} mismatch: {got} vs {exp}")
    if not (p1_j["min_S3_over_T"] < S3_TARGET and p1_j["T_n_GeV"] > 0.0):
        raise ValueError("fixed benchmark point is not perturbatively nucleating")

    # Independently check bare-mass matching & 5-term Clausius-Clapeyron on every run
    max_cc_diff = 0.0
    fixed_rt_sum = 0
    fixed_by_lbl = {}
    ablate_rejected = 0
    for r in runs:
        lbl = r["label"]
        Tsim = r["T_sim_GeV"]
        a_sim = r["aT"] / Tsim
        c1h = (N_H + 2) * LH + 0.45
        c1s = 3.0 * 0.50 + N_H * 0.45
        c2h = 2.0 * (N_H + 2) * LH * LH + 2.0 * 0.45 * 0.45
        c2s = 6.0 * 0.50 * 0.50 + 2.0 * N_H * 0.45 * 0.45
        mh3 = bp["mu_h_sq"] + bp["c_h"] * Tsim * Tsim
        ms3 = bp["mu_s_sq"] + bp["c_s"] * Tsim * Tsim
        mh_ex_exp = a_sim * a_sim * (mh3 - (SIGMA_WATSON / (4.0 * PI * a_sim)) * c1h * Tsim + c2h * Tsim * Tsim / (16.0 * PI * PI) * (math.log(6.0 / r["aT"]) + ZETA_LAT))
        ms_ex_exp = a_sim * a_sim * (ms3 - (SIGMA_WATSON / (4.0 * PI * a_sim)) * c1s * Tsim + c2s * Tsim * Tsim / (16.0 * PI * PI) * (math.log(6.0 / r["aT"]) + ZETA_LAT))
        if abs(r["bare_mass_check"]["mh2_exact"] - mh_ex_exp) > 1e-8 or abs(r["bare_mass_check"]["ms2_exact"] - ms_ex_exp) > 1e-8:
            raise ValueError(f"bare_mass_check exact mismatch in {lbl}")

        lt = r["lattice"]
        if lbl.startswith("fixed_"):
            if not (lt["bracket_found"] and lt["valid"] and lt["dOh_over_V"] > 0 and lt["dOs_over_V"] < 0 and lt["barrier_log"] > 0 and lt["L_over_T4"] > 0):
                raise ValueError(f"fixed run {lbl} failed validity/coexistence checks")
            Tc = lt["T_c_GeV"]
            dlog = 2.0 * (math.log(6.0 / (a_sim * Tc)) + ZETA_LAT) - 1.0
            dmh_dT = a_sim * a_sim * (2.0 * bp["c_h"] * Tc - (SIGMA_WATSON / (4.0 * PI * a_sim)) * c1h + c2h * Tc / (16.0 * PI * PI) * dlog)
            dms_dT = a_sim * a_sim * (2.0 * bp["c_s"] * Tc - (SIGMA_WATSON / (4.0 * PI * a_sim)) * c1s + c2s * Tc / (16.0 * PI * PI) * dlog)
            dSdT = (
                0.5 * dmh_dT * lt["dOh_over_V"]
                + 0.5 * dms_dT * lt["dOs_over_V"]
                + 0.25 * a_sim * LH * lt["dOhh_over_V"]
                + 0.25 * a_sim * 0.50 * lt["dOss_over_V"]
                + 0.5 * a_sim * 0.45 * lt["dOhs_over_V"]
            )
            L_rec = dSdT / (a_sim ** 3 * Tc * Tc)
            cc_diff = max(abs(L_rec - lt["L_over_T4"]), abs(lt["L_over_T4"] - lt["L_fd_over_T4"]))
            max_cc_diff = max(max_cc_diff, cc_diff)
            if cc_diff > 1e-5:
                raise ValueError(f"Clausius-Clapeyron mismatch in {lbl}: diff={cc_diff:.3e}")
            alpha_exp = lt["L_over_T4"] / (4.0 * (PI * PI / 30.0) * G_STAR)
            if abs(lt["alpha_theta"] - alpha_exp) > 1e-8:
                raise ValueError(f"alpha_theta convention mismatch in {lbl}")
            fixed_rt_sum += r["muca"]["total_round_trips"]
            fixed_by_lbl[lbl] = r
        else:
            if lt["bracket_found"] or lt["valid"]:
                raise ValueError(f"expected single-bug ablation {lbl} to fail bracketing")
            ablate_rejected += 1

    # Check monotonic finite-volume Tc convergence across aT=1/3: L=8 > 10 > 12 > 16 > 2L
    t8, t10, t12, t16 = (fixed_by_lbl[k]["lattice"]["T_c_GeV"] for k in ("fixed_L8_a3", "fixed_L10_a3", "fixed_L12_a3", "fixed_L16_a3"))
    if not (t8 > t10 > t12 > t16 > r2["Tc"]):
        raise ValueError(f"expected monotonic finite-volume Tc decrease: {t8}, {t10}, {t12}, {t16}, 2L={r2['Tc']}")

    l16 = fixed_by_lbl["fixed_L16_a3"]["lattice"]
    z2l = (l16["L_over_T4"] - r2["L_T4"]) / l16["L_err"]
    z1l = (l16["L_over_T4"] - r1["L_T4"]) / l16["L_err"]
    return {
        "data": data,
        "fixed_by_lbl": fixed_by_lbl,
        "fixed_rt_sum": fixed_rt_sum,
        "ablate_rejected": ablate_rejected,
        "max_cc_diff": max_cc_diff,
        "z2l_L16": z2l,
        "z1l_L16": z1l,
        "r1": r1,
        "r2": r2,
    }


# ---------------------------------------------------------------------------
# 7. Privacy & hygiene scanner (no raw forbidden literals in source!)
# ---------------------------------------------------------------------------

def scan_bytes_hygiene(name: str, data: bytes, is_text: bool = True) -> list[str]:
    issues: list[str] = []
    if b"\r\n" in data:
        issues.append(f"{name}: CRLF detected")
    if not is_text:
        return issues
    text = data.decode("utf-8")
    if text and not text.endswith("\n"):
        issues.append(f"{name}: missing trailing newline")
    for ln_no, line in enumerate(text.splitlines(), 1):
        if line != line.rstrip(" \t"):
            issues.append(f"{name}:{ln_no}: trailing whitespace")
            break
    low = text.lower()
    # Word & underscore subtoken SHA-256 check
    for tok in re.findall(r"[a-z0-9_]+", low):
        if sha256_str(tok) in FORBIDDEN_TOKEN_HASHES:
            issues.append(f"{name}: forbidden token hash hit")
            break
        for sub in tok.split("_"):
            if sub and sha256_str(sub) in FORBIDDEN_TOKEN_HASHES:
                issues.append(f"{name}: forbidden subtoken hash hit")
                break
    # Path prefix SHA-256 check
    for seg in re.findall(r"(?:^|[\s'\"(=:,])/([a-z0-9_.-]+)", low):
        if sha256_str(seg) in FORBIDDEN_PATH_HASHES:
            issues.append(f"{name}: forbidden path prefix hit")
            break
    # Hostname prefix+digits SHA-256 check
    for pref in re.findall(r"\b([a-z]+)\d+\b", low):
        if sha256_str(pref) in FORBIDDEN_HOST_PREFIX_HASHES:
            issues.append(f"{name}: forbidden host token hit")
            break
    # Email / UUID structural checks
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        issues.append(f"{name}: email pattern hit")
    if re.search(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", low):
        issues.append(f"{name}: UUID pattern hit")
    # Draft placeholder checks
    for ph in re.findall(r"<[a-z_]+>", low):
        if sha256_str(ph) in FORBIDDEN_DRAFT_HASHES:
            issues.append(f"{name}: draft placeholder hit")
            break
    return issues


def verify_privacy_and_hygiene(root: Path = ROOT) -> tuple[int, int]:
    all_issues: list[str] = []
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts and "trace" not in p.parts
    )
    for p in files:
        if p.suffix == ".pyc":
            all_issues.append(f"{p.name}: .pyc file present")
        rel = str(p.relative_to(root))
        raw = p.read_bytes()
        if p.suffix == ".gz":
            dec = gzip.decompress(raw)
            all_issues.extend(scan_bytes_hygiene(f"{rel}[decompressed]", dec, is_text=True))
        else:
            all_issues.extend(scan_bytes_hygiene(rel, raw, is_text=True))
    if all_issues:
        raise ValueError("hygiene/privacy violations: " + "; ".join(all_issues))
    return len(files), len([p for p in files if p.suffix == ".gz"])


# ---------------------------------------------------------------------------
# 8. Fail-closed tamper tests (16 real tests calling actual verifier paths)
# ---------------------------------------------------------------------------

def _expect_fail(name: str, fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    raise AssertionError(f"tamper test {name} FAILED to reject corrupted input")


def run_tamper_tests(shards: list[dict], solve_bytes: bytes, fixed_data: dict) -> int:
    passed = 0
    # T1: Corrupted gzip shard bytes rejected by verify_archive
    bad_gz = bytearray((ROOT / "data" / "results_0.json.gz").read_bytes())
    bad_gz[-1] ^= 0xFF
    passed += _expect_fail("T1_bad_gz_sha", lambda: verify_archive(override_shard_bytes={0: bytes(bad_gz)}))

    # T2: Scrubbed solve.cpp single-byte flip rejected by verify_archive
    bad_cpp = bytearray(solve_bytes)
    bad_cpp[10] ^= 0x01
    passed += _expect_fail("T2_bad_solve_sha", lambda: verify_archive(override_solve_bytes=bytes(bad_cpp)))

    # T3: Negated 2-loop sunset sign rejected by exact RG invariance check
    passed += _expect_fail("T3_negated_sunset_RG", lambda: verify_theorem1_symbolic(sunset_sign=-1))

    # T4: Factor-of-2 error in H_ms sunset coeff rejected by RG invariance check
    passed += _expect_fail("T4_wrong_H_coeff_RG", lambda: verify_theorem1_symbolic(h_coeff_num=2))

    # T5: Sub-threshold portal coupling (interior minimum allowed) rejected
    passed += _expect_fail("T5_interior_min_allowed", lambda: verify_no_interior_minimum(LH, LS, 0.20))

    # T6: Wrong lambda_hs* bracket rejected
    passed += _expect_fail("T6_wrong_lhs_star", lambda: verify_theorem1_arb(shards, expected_lhs_star_lo=3890000))

    # T7: Wrong J_B dim-6 coefficient rejected by Matsubara derivation check
    passed += _expect_fail("T7_wrong_dim6_c3", lambda: verify_theorem2_dr_symbolic(expected_c6_num=2))

    # T8: Wrong alpha convention ratio rejected
    passed += _expect_fail("T8_wrong_alpha_ratio", lambda: verify_theorem3_sensitivities(alpha_code_over_theta_num=1, alpha_code_over_theta_den=1))

    # T9: Buggy line-529 kernel (new_p2) MUST FAIL strict zero-residual DB check
    passed += _expect_fail("T9_buggy_new_p2_DB", lambda: verify_detailed_balance_kernel(use_buggy_new_p2=True, require_zero_residual=True))

    # T10: Mutated shard T_c_GeV rejected by verify_all_shards
    bad_shards = copy.deepcopy(shards)
    bad_shards[0]["perturbative_3d_1loop"]["T_c_GeV"] += 0.05
    passed += _expect_fail("T10_mutated_shard_Tc", lambda: verify_all_shards(bad_shards))

    # T11: Dropped shard (15 != 16) rejected by verify_all_shards
    passed += _expect_fail("T11_missing_shard", lambda: verify_all_shards(shards[:-1]))

    # T12: Mutated shard c_h rejected by verify_all_shards
    bad_shards2 = copy.deepcopy(shards)
    bad_shards2[5]["parameters"]["c_h"] += 1e-4
    passed += _expect_fail("T12_mutated_shard_ch", lambda: verify_all_shards(bad_shards2))

    # T13: Synthetic forbidden token (constructed via bytes, no literal) rejected
    tok = bytes([120, 104, 117, 97, 110, 103, 54])  # matches hash only
    def _t13():
        if scan_bytes_hygiene("tmp", b"ok " + tok + b"\n"):
            raise ValueError("rejected")
    passed += _expect_fail("T13_privacy_token", _t13)

    # T14: CRLF and trailing whitespace rejected
    def _t14():
        if scan_bytes_hygiene("tmp", b"line1  \r\n"):
            raise ValueError("rejected")
    passed += _expect_fail("T14_crlf_and_tws", _t14)

    # T15: Mutated L_over_T4 in fixed benchmark JSON fails Clausius-Clapeyron check
    bad_fx = copy.deepcopy(fixed_data)
    bad_fx["runs"][3]["lattice"]["L_over_T4"] += 0.05
    passed += _expect_fail("T15_mutated_fixed_L_CC", lambda: verify_fixed_solver(override_data=bad_fx))

    # T16: Re-introducing buggy new_p2 in solve_fixed.cpp rejected
    bad_fcpp = (ROOT / "solve_fixed.cpp").read_text(encoding="utf-8").replace(
        "const double p2s = buggy_new_p2 ? np2s : cur_p2;",
        "const double p2s = np2s;",
    )
    passed += _expect_fail("T16_reverted_fixed_cur_p2", lambda: verify_fixed_solver(override_data=fixed_data, override_cpp_text=bad_fcpp))

    return passed


def main() -> None:
    manifest, shards, solve_bytes = verify_archive()
    t1_sym = verify_theorem1_symbolic()
    t1_arb = verify_theorem1_arb(shards)
    t2_sym = verify_theorem2_dr_symbolic()
    jb_rows = verify_jb_rigorous_arb()
    t2_pert = verify_theorem2_pert_table()
    t3 = verify_theorem3_sensitivities()
    db_bug = verify_detailed_balance_kernel(use_buggy_new_p2=True, require_zero_residual=False)
    db_fix = verify_detailed_balance_kernel(use_buggy_new_p2=False, require_zero_residual=True)
    aud = verify_all_shards(shards)
    fx = verify_fixed_solver()
    n_tamper = run_tamper_tests(shards, solve_bytes, fx["data"])
    n_files, n_gz = verify_privacy_and_hygiene()

    print("PC-012168 XSM EWPT 3D-EFT PARTIAL RESULT VERIFIED")
    print(f"flint_dps: {ctx.dps}")
    print(
        f"bundle: solve_cpp_sha256={manifest['solve_cpp']['sha256'][:16]} "
        f"shards={len(shards)} raw_bytes={manifest['total_raw_bytes']} gz_bytes={manifest['total_gz_bytes']}"
    )
    print(f"thm1_power_count: omega={t1_sym['omega']} c2_h=({t1_sym['c2_h']}) c2_s=({t1_sym['c2_s']}) RG_invariance=PASS")
    print(
        f"thm1_coexistence: lhs_thresh=[{t1_arb['lhs_thresh'][0]},{t1_arb['lhs_thresh'][1]}] "
        f"lhs_star=[{t1_arb['lhs_star'][0]},{t1_arb['lhs_star'][1]}] "
        f"lhs_mh0=[{t1_arb['lhs_mh0'][0]},{t1_arb['lhs_mh0'][1]}] max_det_Huv={t1_arb['det_max']:.4f}"
    )
    r0, r3, r12, r15 = (t1_arb["residuals"][i] for i in (0, 3, 12, 15))
    print(
        f"thm1_sunset_err: t0_dmh={r0['dmh_T2'][2]}..{r0['dmh_T2'][3]}({r0['frac_h_pct'][2]}%) "
        f"t0_dms={r0['dms_T2'][2]}..{r0['dms_T2'][3]}({r0['frac_s_pct'][2]}%) "
        f"t15_dmh={r15['dmh_T2'][2]}..{r15['dmh_T2'][3]}({r15['frac_h_pct'][2]}%) "
        f"t15_dms={r15['dms_T2'][2]}..{r15['dms_T2'][3]}({r15['frac_s_pct'][2]}%)"
    )
    print(
        f"thm2_dr_match: c_lh=({t2_sym['c_lh']}) c_ls=({t2_sym['c_ls']}) c_lhs=({t2_sym['c_lhs']}) "
        f"c3={t2_sym['c3']} c4={t2_sym['c4']} radius=2*pi"
    )
    jb_sel = {r["y"]: r for r in jb_rows}
    print(
        "thm2_jb_bounds: "
        + " ".join(
            f"y{y}(r4={jb_sel[y]['r4_pct'][2]}..{jb_sel[y]['r4_pct'][3]}%,r6={jb_sel[y]['r6_pct'][2]}..{jb_sel[y]['r6_pct'][3]}%)"
            for y in ("1.0", "2.0", "3.0", "3.75", "4.0")
        )
    )
    print(
        "thm2_1L_vs_2L_L: "
        + " ".join(
            f"lhs{r['lhs']:.2f}(dTc={r['err_Tc_pct']:+.1f}%,dL={r['err_L_pct']:+.1f}%,mu3={r['mu3_band_pct']:.2f}%,d6={r['dim6_shift_pct']:+.2f}%)"
            for r in t2_pert
            if r["lhs"] in (0.65, 0.90, 1.20, 1.60)
        )
    )
    print(
        f"thm3_sens: alpha_code/alpha_theta={t3['alpha_code_over_theta']} "
        f"dln_eta/dln_sig={t3['dln_eta_dsig']} "
        f"Gamma_10pct_sig=[{t3['gamma_10pct_sigma_e18'][0]},{t3['gamma_10pct_sigma_e18'][1]}]e18 "
        f"GW_1L/2L_lhs160_a2=[{t3['gw_1L_over_2L_a2_lhs160'][0]},{t3['gw_1L_over_2L_a2_lhs160'][1]}]x "
        f"det=[{t3['gw_1L_over_2L_det_lhs160'][0]},{t3['gw_1L_over_2L_det_lhs160'][1]}]x"
    )
    print(
        f"thm4_db_defect: buggy_stat_res={db_bug['stat_res']:.4e} bias_s2={db_bug['bias_s2_pct']:+.2f}% "
        f"bias_p2={db_bug['bias_p2_pct']:+.2f}% | fixed_stat_res={db_fix['stat_res']:.2e}"
    )
    print(
        f"shard_audit: max_param_err={aud['max_param_err']:.2e} max_pert_err={aud['max_pert_err']:.2e} "
        f"rt_zero={aud['rt_zero']}/16 tc_fallback={len(aud['fallback_ids'])}/16 "
        f"bar_zero={len(aud['barrier_zero_ids'])}/16 inv_dOs={len(aud['inv_dos_ids'])}/16 "
        f"pert_Tn_zero={aud['pert_tn_zero']}/16 lat_Tn_pos={len(aud['lat_tn_pos'])}/16 "
        f"acc=[{aud['acc_range'][0]:.3f},{aud['acc_range'][1]:.3f}]"
    )
    print(
        f"shard_diag: ulp_err_t2={aud['ulp_pred']:.6e} t3_M_H_exp={aud['task3_M_H_exp']:.3f} "
        "min_S3T=" + ",".join(f"{k:.2f}:{v:.1f}" for k, v in aud["min_s3_by_lhs"].items())
    )
    f8 = fx["fixed_by_lbl"]["fixed_L8_a3"]
    f10 = fx["fixed_by_lbl"]["fixed_L10_a3"]
    f12 = fx["fixed_by_lbl"]["fixed_L12_a3"]
    f16 = fx["fixed_by_lbl"]["fixed_L16_a3"]
    f12a4 = fx["fixed_by_lbl"]["fixed_L12_a4"]
    print(
        f"fixed_bench: solve_fixed_sha256={FIXED_CPP_SHA256[:16]} json_sha256={FIXED_JSON_SHA256[:16]} "
        f"lhs=0.45 ls=0.50 Tct=115 min_S3T_1L={f8['pert_1L']['min_S3_over_T']:.1f} "
        f"Tc_1L={fx['r1']['Tc']:.2f} Tc_2L={fx['r2']['Tc']:.2f} L_1L={fx['r1']['L_T4']:.4f} L_2L={fx['r2']['L_T4']:.4f}"
    )
    print(
        f"fixed_runs: Tc(L8,12a4,10,12,16)={f8['lattice']['T_c_GeV']:.2f},{f12a4['lattice']['T_c_GeV']:.2f},"
        f"{f10['lattice']['T_c_GeV']:.2f},{f12['lattice']['T_c_GeV']:.2f},{f16['lattice']['T_c_GeV']:.2f} "
        f"L16={f16['lattice']['L_over_T4']:.4f}+/-{f16['lattice']['L_err']:.4f}(z2L={fx['z2l_L16']:+.2f},z1L={fx['z1l_L16']:+.2f}) "
        f"sig16={f16['lattice']['sigma_over_T3']:.4f} bar16={f16['lattice']['barrier_log']:.3f} "
        f"rt_sum={fx['fixed_rt_sum']} max_CC_diff={fx['max_cc_diff']:.2e} ablate_rej={fx['ablate_rejected']}/2"
    )
    print(f"tamper_tests: {n_tamper}/16 PASSED")
    print(f"privacy_and_hygiene: PASS (files={n_files}, gz={n_gz}, 0 CRLF, 0 trailing ws, 0 draft markers, 0 private matches)")


if __name__ == "__main__":
    main()
