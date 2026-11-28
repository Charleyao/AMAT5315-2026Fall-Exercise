//! Exact inference for the ASIA network by tensor contraction.
//!
//! The binary is deliberately small: parse a UAI MARKOV model, build factors
//! as tenferro tensors, contract them with einsum on the CPU backend, and
//! compare the result with an independent exhaustive enumeration.

pub mod bp;
pub mod bp_report;
pub mod case;
pub mod enumeration;
pub mod large;
pub mod network;
pub mod plan;
pub mod plan_exec;
pub mod promedus;
pub mod report;
pub mod uai;
pub mod validation;

pub use bp::{BpSettings, run_bp};
pub use bp_report::BpRunReport;
pub use case::Case;
pub use enumeration::{Comparison, EnumerationResult};
pub use network::ContractionResult;
pub use plan::{OrderMethod, Plan};
pub use report::RunReport;
pub use uai::{Factor, Model, VARIABLE_NAMES};
pub use validation::{IsingValidation, MatrixValidation, TensorValidation};
