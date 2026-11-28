//! Exact inference for the ASIA network by tensor contraction.
//!
//! The binary is deliberately small: parse a UAI MARKOV model, build factors
//! as tenferro tensors, contract them with einsum on the CPU backend, and
//! compare the result with an independent exhaustive enumeration.

pub mod case;
pub mod enumeration;
pub mod network;
pub mod plan;
pub mod plan_exec;
pub mod report;
pub mod uai;
pub mod validation;

pub use case::Case;
pub use enumeration::{Comparison, EnumerationResult};
pub use network::ContractionResult;
pub use plan::{OrderMethod, Plan};
pub use report::RunReport;
pub use uai::{Factor, Model, VARIABLE_NAMES};
pub use validation::{IsingValidation, MatrixValidation, TensorValidation};
