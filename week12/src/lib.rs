//! Library for `branchopt`, the week 12 spin-glass branching-rule study.

pub mod instance;
pub mod model;
pub mod run;
pub mod splitmix;

pub use run::{format_table, run_gap, GapParams, Row, MODE_GAP, SCHEMA};
