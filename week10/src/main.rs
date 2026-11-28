use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use faer::{Mat, Par};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

/// Matrix size: a 512 x 512 matrix.
const N: usize = 512;
/// Fixed RNG seed.
const SEED: u64 = 2026;
/// Truncation ranks for the SVD reconstructions.
const RANKS: [usize; 5] = [16, 64, 128, 256, 512];

fn main() {
    let out_dir = PathBuf::from("runs/svd");
    fs::create_dir_all(&out_dir).expect("create runs/svd directory");

    // ---- 1. Generate the random matrix -------------------------------------
    //
    // RNG: rand::rngs::StdRng (ChaCha block cipher, 12 rounds), seeded with
    // `SeedableRng::seed_from_u64(2026)`. Each entry is an independent draw
    // from `rand_distr::StandardNormal`.
    //
    // Fill order is row-major: entry (i, j) receives RNG draw k = i * N + j.
    // This order is part of the reproducibility contract.
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut matrix = Mat::<f64>::zeros(N, N);
    for i in 0..N {
        for j in 0..N {
            matrix[(i, j)] = rng.sample(StandardNormal);
        }
    }
    write_matrix(&out_dir.join("matrix.npy"), &matrix);
    println!("wrote runs/svd/matrix.npy  ({}x{})", N, N);

    // ---- 2. Singular values via full SVD (A = U S V^H) ---------------------
    let svd = matrix.svd(Par::Seq).expect("SVD did not converge");
    let s = svd.S();
    let singular_values: Vec<f64> = (0..N).map(|i| s[i]).collect();
    write_vector(&out_dir.join("singular_values.npy"), &singular_values);
    println!(
        "wrote runs/svd/singular_values.npy  ({} values; s[0] = {:.12e}, s[{}] = {:.12e})",
        N,
        singular_values[0],
        N - 1,
        singular_values[N - 1]
    );

    let u = svd.U();
    let v = svd.V();

    // ---- 3. Truncated-SVD reconstructions ----------------------------------
    //
    // rank-k reconstruction: A_k = U[:, :k] * diag(s[:k]) * V[:, :k]^H.
    for &k in &RANKS {
        let mut us = Mat::<f64>::zeros(N, k);
        for i in 0..N {
            for j in 0..k {
                us[(i, j)] = u[(i, j)] * singular_values[j];
            }
        }
        let v_k = v.submatrix(0, 0, N, k);
        let recon = &us * v_k.transpose();

        let name = format!("recon_rank{}.npy", k);
        write_matrix(&out_dir.join(&name), &recon);

        let rel_err = frobenius_relative_error(&recon, &matrix);
        println!(
            "wrote runs/svd/{:<20} rank = {:>3}  rel. Frobenius error = {:.6e}",
            name, k, rel_err
        );
    }

    // ---- 4. Manifest -------------------------------------------------------
    fs::write(out_dir.join("manifest.json"), manifest()).expect("write manifest.json");
    println!("wrote runs/svd/manifest.json");
}

/// Relative Frobenius error ||a - b||_F / ||b||_F for two N x N matrices.
fn frobenius_relative_error(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut err2 = 0.0_f64;
    let mut b2 = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            let d = a[(i, j)] - b[(i, j)];
            err2 += d * d;
            b2 += b[(i, j)] * b[(i, j)];
        }
    }
    (err2 / b2).sqrt()
}

/// Write an N x N matrix as a C-order (row-major) f64 `.npy` file.
fn write_matrix(path: &Path, m: &Mat<f64>) {
    let (nrows, ncols) = m.shape();
    let mut data = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            data.push(m[(i, j)]);
        }
    }
    write_npy(path, &[nrows, ncols], &data);
}

/// Write a 1-D slice of f64 as a `.npy` file.
fn write_vector(path: &Path, v: &[f64]) {
    write_npy(path, &[v.len()], v);
}

/// Minimal writer for NumPy `.npy` format v1.0, '<f8' little-endian, C order.
fn write_npy(path: &Path, shape: &[usize], data: &[f64]) {
    let file = File::create(path).unwrap_or_else(|e| panic!("create {}: {}", path.display(), e));
    let mut w = BufWriter::new(file);

    let shape_elems = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let shape_literal = if shape.len() == 1 {
        format!("({},)", shape_elems)
    } else {
        format!("({})", shape_elems)
    };
    let dict = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': {}, }}",
        shape_literal
    );

    // Header data is the dict, padded with spaces and terminated by a single
    // trailing '\n'. Padding is chosen so that 6 (magic) + 2 (version) +
    // 2 (header length) + HEADER_LEN is a multiple of 64 bytes (npy v1.0).
    let dict_len = dict.len();
    let hlen = dict_len + 1; // dict plus the terminating newline
    let padlen = (64 - ((10 + hlen) % 64)) % 64;
    let mut header = dict.into_bytes();
    header.extend(std::iter::repeat_n(b' ', padlen));
    header.push(b'\n');

    w.write_all(b"\x93NUMPY").unwrap();
    w.write_all(&[1u8, 0u8]).unwrap();
    w.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    w.write_all(&header).unwrap();
    for x in data {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
}

/// Machine-readable record of what was generated and how.
fn manifest() -> String {
    let json = r#"{
  "seed": {seed},
  "rng": "rand::rngs::StdRng (ChaCha block cipher, 12 rounds), seeded with SeedableRng::seed_from_u64({seed})",
  "distribution": "rand_distr::StandardNormal",
  "fill_order": "row-major; entry (i, j) receives RNG draw k = i * 512 + j",
  "matrix": {"shape": [512, 512], "file": "matrix.npy"},
  "singular_values": {"shape": [512], "file": "singular_values.npy"},
  "reconstructions": [
    {"rank": 16, "file": "recon_rank16.npy"},
    {"rank": 64, "file": "recon_rank64.npy"},
    {"rank": 128, "file": "recon_rank128.npy"},
    {"rank": 256, "file": "recon_rank256.npy"},
    {"rank": 512, "file": "recon_rank512.npy"}
  ],
  "svd": "faer Mat::svd (full SVD), A = U S V^H",
  "npy": "format v1.0, '<f8' little-endian, C order (fortran_order = False)"
}
"#;
    json.replace("{seed}", &SEED.to_string())
}
