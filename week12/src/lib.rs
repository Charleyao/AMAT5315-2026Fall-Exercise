//! Library for `branchopt`, the week 12 spin-glass branching-rule study.

pub mod bnb;
pub mod eval;
pub mod instance;
pub mod model;
pub mod neural;
pub mod run;
pub mod splitmix;

pub use bnb::{run_bnb, BnbParams, Policy, MODE_BNB};
pub use eval::{run_eval, EvalParams, MODE_EVAL};
pub use run::{format_table, run_gap, GapParams, Row, MODE_GAP, SCHEMA};
