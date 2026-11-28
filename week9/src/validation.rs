//! Small tensor-contraction validations required by Part 2.
//!
//! Matrix multiplication and a three-spin Ising ring are computed with the
//! same tenferro CPU/einsum path used for the ASIA network.  The Python script
//! `scripts/validate_numpy.py` recomputes every number independently with
//! NumPy and enforces absolute error < 1e-12.

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::network::contract;
use crate::uai::{Factor, Model};

#[derive(Debug, Clone)]
pub struct MatrixValidation {
    /// A and B are reported in ordinary row-major mathematical notation.
    pub a: [[f64; 2]; 2],
    pub b: [[f64; 2]; 2],
    pub ab: [[f64; 2]; 2],
    pub trace_ab: f64,
}

#[derive(Debug, Clone)]
pub struct IsingValidation {
    pub beta: f64,
    pub j: f64,
    pub spins: usize,
    pub partition_function: f64,
    pub free_energy: f64,
    pub nearest_neighbor_correlation: f64,
    pub magnetization: f64,
}

#[derive(Debug, Clone)]
pub struct TensorValidation {
    pub matrix: MatrixValidation,
    pub ising: IsingValidation,
}

/// Run both validation problems on the serial CPU backend.
///
/// # Errors
/// Propagates tenferro construction or contraction errors.
pub fn validate() -> Result<TensorValidation, String> {
    Ok(TensorValidation {
        matrix: validate_matrix()?,
        ising: validate_ising()?,
    })
}

fn validate_matrix() -> Result<MatrixValidation, String> {
    let a = [[1.0, 2.0], [3.0, 4.0]];
    let b = [[2.0, 0.0], [1.0, 2.0]];

    let a_tensor = row_major_matrix_tensor(a)?;
    let b_tensor = row_major_matrix_tensor(b)?;
    let mut engine = CpuEngine::serial();

    let product = [&a_tensor, &b_tensor]
        .einsum("ij,jk->ik", &mut engine)
        .map_err(|error| format!("matrix multiply contraction failed: {error}"))?;
    let shape = product.shape().to_vec();
    if shape != vec![2, 2] {
        return Err(format!("matrix product has unexpected shape {shape:?}"));
    }
    let data = product
        .as_slice::<f64>()
        .map_err(|error| format!("matrix product was not f64: {error}"))?;
    // Output axes are i,k and the buffer is column-major.
    let ab = [[data[0], data[2]], [data[1], data[3]]];

    let trace_tensor = [&a_tensor, &b_tensor]
        .einsum("ij,ji->", &mut engine)
        .map_err(|error| format!("trace contraction failed: {error}"))?;
    let trace_data = trace_tensor
        .as_slice::<f64>()
        .map_err(|error| format!("trace was not f64: {error}"))?;
    if trace_data.len() != 1 {
        return Err(format!(
            "trace contraction returned shape {:?}",
            trace_tensor.shape()
        ));
    }

    Ok(MatrixValidation {
        a,
        b,
        ab,
        trace_ab: trace_data[0],
    })
}

fn row_major_matrix_tensor(matrix: [[f64; 2]; 2]) -> Result<Tensor, String> {
    // tenferro is column-major; transpose the host buffer when constructing.
    Tensor::from_vec_col_major(
        vec![2, 2],
        vec![matrix[0][0], matrix[1][0], matrix[0][1], matrix[1][1]],
    )
    .map_err(|error| format!("could not build matrix tensor: {error}"))
}

fn validate_ising() -> Result<IsingValidation, String> {
    let beta = 0.5f64;
    let j = 1.0f64;
    let dims = vec![2usize; 3];
    let spins = 3usize;

    let edges = [(0usize, 1usize), (1, 2), (2, 0)];
    let mut factors = Vec::with_capacity(spins);
    for &(left, right) in &edges {
        let mut values = Vec::with_capacity(4);
        for left_state in 0..2 {
            for right_state in 0..2 {
                let s_left = spin(left_state);
                let s_right = spin(right_state);
                values.push((beta * j * s_left * s_right).exp());
            }
        }
        factors.push(Factor {
            vars: vec![left, right],
            values,
        });
    }
    let model = Model {
        dims: dims.clone(),
        factors: factors.clone(),
    };
    let mut engine = CpuEngine::serial();

    let z_tensor = contract(&model, &factors, &[], &mut engine)?;
    let z = scalar(&z_tensor, "Ising partition function")?;

    let mut correlation_factors = factors.clone();
    correlation_factors.push(Factor {
        vars: vec![0, 1],
        values: vec![
            spin(0) * spin(0),
            spin(1) * spin(0),
            spin(0) * spin(1),
            spin(1) * spin(1),
        ],
    });
    let numerator_tensor = contract(&model, &correlation_factors, &[], &mut engine)?;
    let numerator = scalar(&numerator_tensor, "Ising correlation numerator")?;

    let mut magnetization_factors = factors.clone();
    magnetization_factors.push(Factor {
        vars: vec![0],
        values: vec![spin(0), spin(1)],
    });
    let magnetization_tensor = contract(&model, &magnetization_factors, &[], &mut engine)?;
    let magnetization_numerator = scalar(&magnetization_tensor, "Ising magnetization numerator")?;

    if !(z.is_finite() && z > 0.0) {
        return Err(format!("Ising partition function is invalid: {z}"));
    }

    Ok(IsingValidation {
        beta,
        j,
        spins,
        partition_function: z,
        free_energy: -z.ln() / beta,
        nearest_neighbor_correlation: numerator / z,
        magnetization: magnetization_numerator / z,
    })
}

fn spin(state: usize) -> f64 {
    if state == 0 { -1.0 } else { 1.0 }
}

fn scalar(tensor: &Tensor, description: &str) -> Result<f64, String> {
    let data = tensor
        .as_slice::<f64>()
        .map_err(|error| format!("{description} was not f64: {error}"))?;
    if data.len() != 1 {
        return Err(format!(
            "{description} returned shape {:?}, expected a scalar",
            tensor.shape()
        ));
    }
    Ok(data[0])
}
