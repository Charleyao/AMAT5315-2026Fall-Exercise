//! Boundary-MPS solver for the zero-field open square Ising model.
//!
//! H = -sum_edges s_i s_j with s_i = +-1, no field, open edges, J = k_B = 1
//! and K = 1/T. The partition function is contracted row by row with the
//! boundary MPS described in `thermo.design.toml`.
//!
//! This is a separate binary (`thermo`); the Part 1 SVD program in
//! `src/main.rs` is untouched.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use faer::{Mat, Par};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    method: String,
    l: usize,
    k: f64,
    chi: usize,
    out: PathBuf,
}

fn take_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next()
        .ok_or_else(|| format!("missing value after {flag}"))
}

fn parse_args() -> Result<Args, String> {
    let mut method: Option<String> = None;
    let mut l: Option<usize> = None;
    let mut k: Option<f64> = None;
    let mut chi: Option<usize> = None;
    let mut out: Option<PathBuf> = None;

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--method" => method = Some(take_value(&mut it, &flag)?),
            "--l" => {
                l = Some(
                    take_value(&mut it, &flag)?
                        .parse()
                        .map_err(|_| "invalid --l".to_string())?,
                )
            }
            "--k" => {
                k = Some(
                    take_value(&mut it, &flag)?
                        .parse()
                        .map_err(|_| "invalid --k".to_string())?,
                )
            }
            "--chi" => {
                chi = Some(
                    take_value(&mut it, &flag)?
                        .parse()
                        .map_err(|_| "invalid --chi".to_string())?,
                )
            }
            "--out" => out = Some(PathBuf::from(take_value(&mut it, &flag)?)),
            other => return Err(format!("unknown argument {other}")),
        }
    }

    let method = method.ok_or("missing required --method")?;
    if method != "boundary" {
        return Err(format!("unsupported --method {method:?} (only \"boundary\")"));
    }
    let l = l.ok_or("missing required --l")?;
    if l < 2 {
        return Err("--l must be at least 2".to_string());
    }
    let k = k.ok_or("missing required --k")?;
    if !k.is_finite() || k < 0.0 {
        return Err("--k must be finite and >= 0".to_string());
    }
    let chi = chi.ok_or("missing required --chi")?;
    if chi < 1 {
        return Err("--chi must be at least 1".to_string());
    }
    let out = out.ok_or("missing required --out")?;

    Ok(Args { method, l, k, chi, out })
}

// ---------------------------------------------------------------------------
// 3-index MPS tensor: data[(a * 2 + v) * dr + b]
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct T3 {
    dl: usize,
    d: usize,
    dr: usize,
    data: Vec<f64>,
}

impl T3 {
    fn zeros(dl: usize, d: usize, dr: usize) -> Self {
        Self { dl, d, dr, data: vec![0.0; dl * d * dr] }
    }
    #[inline]
    fn idx(&self, a: usize, v: usize, b: usize) -> usize {
        (a * self.d + v) * self.dr + b
    }
    #[inline]
    fn get(&self, a: usize, v: usize, b: usize) -> f64 {
        self.data[self.idx(a, v, b)]
    }
    #[inline]
    fn set(&mut self, a: usize, v: usize, b: usize, x: f64) {
        let i = self.idx(a, v, b);
        self.data[i] = x;
    }
    fn frobenius(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }
}

// ---------------------------------------------------------------------------
// Thin SVD of a row-major matrix (faer), returning U, s, V^T and rank.
// ---------------------------------------------------------------------------

fn thin_svd(
    data: &[f64],
    nrows: usize,
    ncols: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize) {
    let mat = Mat::from_fn(nrows, ncols, |i, j| data[i * ncols + j]);
    let svd = mat.thin_svd(Par::Seq).expect("thin SVD failed");
    let u_f = svd.U();
    let v_f = svd.V();
    let s_d = svd.S();
    let r = u_f.ncols();

    let mut u = vec![0.0; nrows * r];
    for i in 0..nrows {
        for j in 0..r {
            u[i * r + j] = u_f[(i, j)];
        }
    }
    let mut s = vec![0.0; r];
    for j in 0..r {
        s[j] = s_d[j];
    }
    let mut vt = vec![0.0; r * ncols];
    for i in 0..r {
        for j in 0..ncols {
            vt[i * ncols + j] = v_f[(j, i)]; // V^T
        }
    }
    (u, s, vt, r)
}

// ---------------------------------------------------------------------------
// Ising site tensor A[r, u, l, d] = sum_s W[s,r] W[s,u] W[s,l] W[s,d]
// and the open-boundary vector b = [1/sqrt(cosh K), 0].
// ---------------------------------------------------------------------------

fn build_site_tensor(k: f64) -> ([f64; 16], [f64; 2]) {
    let ch = k.cosh();
    let sh = k.sinh();
    let mut w = [[0.0f64; 2]; 2];
    for si in 0..2 {
        let spin = 1.0 - 2.0 * (si as f64); // index 0 -> +1, index 1 -> -1
        w[si][0] = ch.sqrt();
        w[si][1] = spin * sh.sqrt();
    }
    let mut a = [0.0f64; 16];
    for r in 0..2 {
        for u in 0..2 {
            for l in 0..2 {
                for d in 0..2 {
                    let mut s = 0.0;
                    for si in 0..2 {
                        s += w[si][r] * w[si][u] * w[si][l] * w[si][d];
                    }
                    a[((r * 2 + u) * 2 + l) * 2 + d] = s;
                }
            }
        }
    }
    let b = [1.0 / ch.sqrt(), 0.0];
    (a, b)
}

// ---------------------------------------------------------------------------
// Absorb one row: contract the row MPO (site tensors with left/right b) into
// the boundary MPS.  Bond dimension grows by at most a factor of two.
// ---------------------------------------------------------------------------

fn apply_row(mps: &[T3], a: &[f64; 16], b: &[f64; 2], l: usize) -> Vec<T3> {
    let aa = |r: usize, u: usize, ll: usize, d: usize| a[((r * 2 + u) * 2 + ll) * 2 + d];
    let mut out = Vec::with_capacity(l);

    // Column 0: absorb the missing left bond with b.
    {
        let m = &mps[0];
        let dr = m.dr;
        let mut t = T3::zeros(1, 2, dr * 2);
        for ai in 0..dr {
            for vp in 0..2 {
                for h in 0..2 {
                    let mut s = 0.0;
                    for v in 0..2 {
                        let mut p0 = 0.0;
                        for ll in 0..2 {
                            p0 += aa(h, v, ll, vp) * b[ll];
                        }
                        s += m.get(0, v, ai) * p0;
                    }
                    t.set(0, vp, ai * 2 + h, s);
                }
            }
        }
        out.push(t);
    }

    // Interior columns.
    for j in 1..l - 1 {
        let m = &mps[j];
        let (dl, _, dr) = (m.dl, m.d, m.dr);
        let mut t = T3::zeros(dl * 2, 2, dr * 2);
        for al in 0..dl {
            for hl in 0..2 {
                for vp in 0..2 {
                    for ai in 0..dr {
                        for h in 0..2 {
                            let mut s = 0.0;
                            for v in 0..2 {
                                s += m.get(al, v, ai) * aa(h, v, hl, vp);
                            }
                            t.set(al * 2 + hl, vp, ai * 2 + h, s);
                        }
                    }
                }
            }
        }
        out.push(t);
    }

    // Last column: absorb the missing right bond with b.
    {
        let m = &mps[l - 1];
        let dl = m.dl;
        let mut t = T3::zeros(dl * 2, 2, 1);
        for al in 0..dl {
            for hl in 0..2 {
                for vp in 0..2 {
                    let mut s = 0.0;
                    for v in 0..2 {
                        let mut pl = 0.0;
                        for rr in 0..2 {
                            pl += b[rr] * aa(rr, v, hl, vp);
                        }
                        s += m.get(al, v, 0) * pl;
                    }
                    t.set(al * 2 + hl, vp, 0, s);
                }
            }
        }
        out.push(t);
    }

    out
}

// ---------------------------------------------------------------------------
// Exact right-to-left SVD sweep (no truncation).
// ---------------------------------------------------------------------------

fn right_to_left_sweep(mps: &mut [T3]) {
    let l = mps.len();
    for j in (1..l).rev() {
        let m = mps[j].clone();
        let (dl, _, dr) = (m.dl, m.d, m.dr);
        let (u, s, vt, r) = thin_svd(&m.data, dl, 2 * dr);
        // M_j becomes V^T, right-canonical (row-orthonormal).
        mps[j] = T3 { dl: r, d: 2, dr, data: vt };

        // Absorb U * diag(s) into M_{j-1}.
        let prev = mps[j - 1].clone();
        let mut npm = T3::zeros(prev.dl, 2, r);
        for a in 0..prev.dl {
            for v in 0..2 {
                for bn in 0..r {
                    let mut acc = 0.0;
                    for bo in 0..dl {
                        acc += prev.get(a, v, bo) * u[bo * r + bn] * s[bn];
                    }
                    npm.set(a, v, bn, acc);
                }
            }
        }
        mps[j - 1] = npm;
    }
}

#[derive(Clone)]
struct BondDiagnostic {
    row: usize,
    bond: usize,
    rank_before: usize,
    rank_after: usize,
    discarded_weight: f64,
    largest_discarded_singular_value: f64,
}

// ---------------------------------------------------------------------------
// Left-to-right SVD sweep with truncation to at most `chi`.
// ---------------------------------------------------------------------------

fn left_to_right_sweep(
    mps: &mut [T3],
    chi: usize,
    row: usize,
    diag: &mut Vec<BondDiagnostic>,
) {
    let l = mps.len();
    for j in 0..l - 1 {
        let m = mps[j].clone();
        let (dl, _, dr) = (m.dl, m.d, m.dr);
        let (u, s, vt, r) = thin_svd(&m.data, dl * 2, dr);
        let k = r.min(chi);

        let total: f64 = s.iter().map(|x| x * x).sum();
        let discarded: f64 = s[k..].iter().map(|x| x * x).sum();
        diag.push(BondDiagnostic {
            row,
            bond: j,
            rank_before: r,
            rank_after: k,
            discarded_weight: if total > 0.0 && discarded > 0.0 {
                discarded / total
            } else {
                0.0
            },
            largest_discarded_singular_value: s.get(k).copied().unwrap_or(0.0),
        });

        // M_j becomes U[:, :k], left-canonical.
        let mut nj = T3::zeros(dl, 2, k);
        for r_i in 0..(dl * 2) {
            for b in 0..k {
                nj.data[r_i * k + b] = u[r_i * r + b];
            }
        }
        mps[j] = nj;

        // Absorb diag(s[:k]) V^T[:k, :] into M_{j+1}.
        let next = mps[j + 1].clone();
        let mut nn = T3::zeros(k, 2, next.dr);
        for bn in 0..k {
            for v in 0..2 {
                for c in 0..next.dr {
                    let mut acc = 0.0;
                    for bo in 0..dr {
                        acc += s[bn] * vt[bn * dr + bo] * next.get(bo, v, c);
                    }
                    nn.set(bn, v, c, acc);
                }
            }
        }
        mps[j + 1] = nn;
    }
}

// ---------------------------------------------------------------------------
// Close the bottom boundary with b: contract each physical leg and multiply
// the resulting matrices.
// ---------------------------------------------------------------------------

fn contract_with_b(mps: &[T3], b: &[f64; 2]) -> (f64, Vec<(usize, usize, Vec<f64>)>) {
    let mut gs = Vec::with_capacity(mps.len());
    for m in mps {
        let (dl, _, dr) = (m.dl, m.d, m.dr);
        let mut g = vec![0.0; dl * dr];
        for a in 0..dl {
            for bb in 0..dr {
                let mut s = 0.0;
                for v in 0..2 {
                    s += m.get(a, v, bb) * b[v];
                }
                g[a * dr + bb] = s;
            }
        }
        gs.push((dl, dr, g));
    }

    let cur_dl = 1usize;
    let mut cur_dr = 1usize;
    let mut cur = vec![1.0f64];
    for (dl, dr, g) in &gs {
        assert_eq!(*dl, cur_dr, "MPS bond dimensions do not match");
        let mut next = vec![0.0f64; cur_dl * *dr];
        for i in 0..cur_dl {
            for j in 0..*dr {
                let mut acc = 0.0;
                for kk in 0..cur_dr {
                    acc += cur[i * cur_dr + kk] * g[kk * *dr + j];
                }
                next[i * *dr + j] = acc;
            }
        }
        cur = next;
        cur_dr = *dr;
    }
    (cur[0], gs)
}

// ---------------------------------------------------------------------------
// Minimal JSON helpers (full f64 precision, no serde dependency).
// ---------------------------------------------------------------------------

fn jf(x: f64) -> String {
    format!("{x:.17e}")
}

fn json_f64_array(values: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&jf(*v));
    }
    s.push(']');
    s
}

fn write_mps_json(path: &std::path::Path, mps: &[T3]) {
    let mut s = String::from("{\n  \"tensors\": [\n");
    for (i, m) in mps.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"shape\": [{}, {}, {}], \"data\": {}}}",
            m.dl,
            m.d,
            m.dr,
            json_f64_array(&m.data)
        ));
        if i + 1 < mps.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ]\n}\n");
    fs::write(path, s).expect("write mps.json");
}

fn write_evidence_json(
    path: &std::path::Path,
    args: &Args,
    b: &[f64; 2],
    logz: f64,
    g: f64,
    elapsed: f64,
    per_row_log_scales: &[f64],
    cumulative_log_scale: f64,
    bottom_contraction: f64,
    mps: &[T3],
    diag: &[BondDiagnostic],
    gs: &[(usize, usize, Vec<f64>)],
) {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!(
        "  \"model\": {{\"l\": {}, \"k\": {}, \"j_coupling\": 1.0, \"field\": 0.0, \"boundary\": \"open\", \"hamiltonian\": \"H = -sum_edges s_i*s_j, s_i = +-1\"}},\n",
        args.l,
        jf(args.k)
    ));
    s.push_str(&format!(
        "  \"settings\": {{\"method\": \"{}\", \"chi\": {}}},\n",
        args.method, args.chi
    ));
    s.push_str(&format!("  \"logZ\": {},\n", jf(logz)));
    s.push_str(&format!("  \"g\": {},\n", jf(g)));
    s.push_str(&format!("  \"solver_time_seconds\": {},\n", jf(elapsed)));
    s.push_str(&format!(
        "  \"normalization\": {{\"per_row_log_scales\": {}, \"cumulative_log_scale\": {}, \"bottom_contraction\": {}}},\n",
        json_f64_array(per_row_log_scales),
        jf(cumulative_log_scale),
        jf(bottom_contraction)
    ));
    s.push_str(&format!("  \"boundary_vector_b\": {},\n", json_f64_array(b)));
    let dims: Vec<usize> = mps.iter().map(|m| m.dr).collect();
    s.push_str(&format!(
        "  \"final_bond_dimensions\": {:?},\n",
        dims
    ));

    s.push_str("  \"truncation\": [\n");
    for (i, d) in diag.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"row\": {}, \"bond\": {}, \"rank_before\": {}, \"rank_after\": {}, \"discarded_weight\": {}, \"largest_discarded_singular_value\": {}}}",
            d.row,
            d.bond,
            d.rank_before,
            d.rank_after,
            jf(d.discarded_weight),
            jf(d.largest_discarded_singular_value)
        ));
        if i + 1 < diag.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ],\n");

    s.push_str("  \"contraction_g_matrices\": [\n");
    for (i, (dl, dr, g)) in gs.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"shape\": [{}, {}], \"data\": {}}}",
            dl,
            dr,
            json_f64_array(g)
        ));
        if i + 1 < gs.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ],\n");

    s.push_str("  \"final_mps_file\": \"mps.json\"\n");
    s.push_str("}\n");
    fs::write(path, s).expect("write evidence.json");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("thermo: {e}");
            eprintln!(
                "usage: thermo --method boundary --l <L> --k <K> --chi <chi> --out <dir>"
            );
            std::process::exit(2);
        }
    };

    let started = Instant::now();
    let (site, b) = build_site_tensor(args.k);
    let l = args.l;

    // Initial boundary MPS: the top-edge vector b on every site.
    let mut mps: Vec<T3> = (0..l)
        .map(|_| {
            let mut t = T3::zeros(1, 2, 1);
            t.set(0, 0, 0, b[0]);
            t.set(0, 1, 0, b[1]);
            t
        })
        .collect();

    let mut per_row_log_scales = Vec::with_capacity(l);
    let mut diag: Vec<BondDiagnostic> = Vec::new();

    for row in 0..l {
        mps = apply_row(&mps, &site, &b, l);
        right_to_left_sweep(&mut mps);
        left_to_right_sweep(&mut mps, args.chi, row, &mut diag);

        // Normalize only the last core and accumulate the log scale.
        let n = mps[l - 1].frobenius();
        if !(n.is_finite() && n > 0.0) {
            eprintln!("thermo: invalid MPS normalization {n}");
            std::process::exit(1);
        }
        for x in mps[l - 1].data.iter_mut() {
            *x /= n;
        }
        per_row_log_scales.push(n.ln());
    }

    let (bottom_contraction, gs) = contract_with_b(&mps, &b);
    let cumulative_log_scale: f64 = per_row_log_scales.iter().sum();
    if !(bottom_contraction.is_finite() && bottom_contraction > 0.0) {
        eprintln!("thermo: bottom contraction is not positive: {bottom_contraction}");
        std::process::exit(1);
    }
    let logz = cumulative_log_scale + bottom_contraction.ln();
    let g = logz / ((l * l) as f64);
    let elapsed = started.elapsed().as_secs_f64();

    fs::create_dir_all(&args.out).expect("create --out directory");
    write_mps_json(&args.out.join("mps.json"), &mps);
    write_evidence_json(
        &args.out.join("evidence.json"),
        &args,
        &b,
        logz,
        g,
        elapsed,
        &per_row_log_scales,
        cumulative_log_scale,
        bottom_contraction,
        &mps,
        &diag,
        &gs,
    );

    let max_discarded = diag
        .iter()
        .map(|d| d.discarded_weight)
        .fold(0.0f64, f64::max);
    let max_retained_bond_dim = diag.iter().map(|d| d.rank_after).max().unwrap_or(0);
    println!(
        "thermo: L={} K={} chi={} logZ={:.15} g={:.15} time={:.6}s max_bond_dim={} max_discarded_weight={:.3e}",
        l, args.k, args.chi, logz, g, elapsed, max_retained_bond_dim, max_discarded
    );
}
