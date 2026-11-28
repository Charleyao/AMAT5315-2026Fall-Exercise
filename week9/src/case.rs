//! The three evidence cases required by Part 2.

/// One named evidence case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub label: &'static str,
    /// `(variable_id, observed_state)`, with state 0 meaning "yes".
    pub observations: Vec<(usize, usize)>,
}

impl Case {
    /// Look up `prior`, `AD` or `ADX` (case-insensitive).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "prior" => Some(Self {
                label: "prior",
                observations: Vec::new(),
            }),
            "ad" => Some(Self {
                label: "AD",
                observations: vec![(0, 0), (7, 0)],
            }),
            "adx" => Some(Self {
                label: "ADX",
                observations: vec![(0, 0), (7, 0), (6, 0)],
            }),
            _ => None,
        }
    }
}
