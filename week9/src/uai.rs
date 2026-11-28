//! Minimal UAI (MARKOV) reader used by the Week 9 exact-inference exercise.
//!
//! The parser keeps factor scopes and values exactly as they appear in the
//! file.  UAI uses row-major order inside a factor: the *last* variable in the
//! scope changes fastest.  That convention is implemented explicitly by
//! [`Factor::value`] and preserved by the tensor conversion in
//! [`crate::network`].

use std::fs;
use std::path::Path;

/// Variable IDs in `asia.uai`: 0–7 are A,T,S,L,B,E,X,D.
pub const VARIABLE_NAMES: [&str; 8] = ["A", "T", "S", "L", "B", "E", "X", "D"];

/// Human-readable name for any variable ID.  ASIA keeps its letter names;
/// larger benchmarks use `v<id>`.
#[must_use]
pub fn variable_name(variable: usize) -> String {
    VARIABLE_NAMES
        .get(variable)
        .map(|name| (*name).to_string())
        .unwrap_or_else(|| format!("v{variable}"))
}

/// Unique einsum label for a variable ID.
///
/// The first 62 IDs use `a-z`, `A-Z`, `0-9`; larger benchmark IDs use CJK
/// alphanumeric code points.  tenferro's flat einsum parser accepts any
/// non-reserved Unicode character as a label.
#[must_use]
pub fn einsum_label(variable: usize) -> char {
    const ASCII: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    if variable < ASCII.len() {
        ASCII[variable] as char
    } else {
        char::from_u32(0x4E00 + u32::try_from(variable - ASCII.len()).unwrap_or(0)).unwrap_or('?')
    }
}

/// A single factor (potential) from the UAI file.
#[derive(Debug, Clone, PartialEq)]
pub struct Factor {
    /// Scope in the original UAI axis order.
    pub vars: Vec<usize>,
    /// Values in UAI row-major order (last scope variable fastest).
    pub values: Vec<f64>,
}

impl Factor {
    /// Number of stored values (the product of the scope dimensions).
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the factor has no values.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Evaluate the factor at a complete assignment.
    ///
    /// UAI index = `sum_k assignment[vars[k]] * prod_{j>k} dim(vars[j])`, so
    /// the last scope variable changes fastest.
    #[must_use]
    pub fn value(&self, dims: &[usize], assignment: &[usize]) -> f64 {
        let mut index = 0usize;
        for (k, &variable) in self.vars.iter().enumerate() {
            let stride: usize = self.vars[k + 1..].iter().map(|&v| dims[v]).product();
            index += assignment[variable] * stride;
        }
        self.values[index]
    }

    /// The factor shape in UAI order.
    #[must_use]
    pub fn shape(&self, dims: &[usize]) -> Vec<usize> {
        self.vars.iter().map(|&v| dims[v]).collect()
    }

    /// The factor shape after the column-major tensor reversal.
    #[must_use]
    pub fn tensor_shape(&self, dims: &[usize]) -> Vec<usize> {
        self.vars.iter().rev().map(|&v| dims[v]).collect()
    }

    /// Convert to a tenferro tensor while preserving the UAI value order.
    ///
    /// tenferro stores column-major buffers: the leftmost axis changes fastest.
    /// UAI stores the last scope variable fastest.  Reversing the axis order
    /// (and therefore the shape) maps UAI row-major index `i` to column-major
    /// index `i` without touching the values.
    ///
    /// # Errors
    /// Returns an error if the tensor shape is inconsistent with the data.
    pub fn to_tensor(&self, dims: &[usize]) -> Result<tenferro_tensor::Tensor, String> {
        let shape = self.tensor_shape(dims);
        let expected: usize = shape.iter().product();
        if expected != self.values.len() {
            return Err(format!(
                "factor scope {:?} has {expected} entries but {} values were read",
                self.vars,
                self.values.len()
            ));
        }
        tenferro_tensor::Tensor::from_vec_col_major(shape, self.values.clone())
            .map_err(|error| format!("could not build factor tensor: {error}"))
    }

    /// Labels in the order of the tensor axes produced by [`Self::to_tensor`].
    #[must_use]
    pub fn tensor_labels(&self) -> Vec<char> {
        self.vars.iter().rev().map(|&v| label(v)).collect()
    }
}

/// Return the original factors plus one delta factor per observation.
///
/// Evidence is applied as a factor rather than by mutating the original
/// potentials, so the parsed model values are never changed.
///
/// # Errors
/// Rejects out-of-range variables, duplicate observations and bad states.
pub fn factors_with_evidence(
    model: &Model,
    evidence: &[(usize, usize)],
) -> Result<Vec<Factor>, String> {
    let mut factors = model.factors.clone();
    let mut seen = vec![false; model.num_vars()];
    for &(variable, state) in evidence {
        model.check_variable(variable)?;
        if state >= model.dims[variable] {
            return Err(format!(
                "observation {variable}={state} is invalid for cardinality {}",
                model.dims[variable]
            ));
        }
        if seen[variable] {
            return Err(format!("variable {variable} is observed more than once"));
        }
        seen[variable] = true;

        let mut values = vec![0.0; model.dims[variable]];
        values[state] = 1.0;
        factors.push(Factor {
            vars: vec![variable],
            values,
        });
    }
    Ok(factors)
}

/// The UAI model.
#[derive(Debug, Clone)]
pub struct Model {
    pub dims: Vec<usize>,
    pub factors: Vec<Factor>,
}

impl Model {
    /// Parse a UAI MARKOV file from memory.
    ///
    /// # Errors
    /// Returns a descriptive error for malformed headers, scopes or values.
    pub fn parse(text: &str) -> Result<Self, String> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let mut cursor = 0usize;

        let header = next_token(&tokens, &mut cursor, "format header")?;
        if header != "MARKOV" {
            return Err(format!(
                "unsupported UAI format {header:?}; expected MARKOV"
            ));
        }

        let num_vars = parse_usize(
            next_token(&tokens, &mut cursor, "number of variables")?,
            "number of variables",
        )?;
        if num_vars == 0 {
            return Err("UAI model has no variables".to_string());
        }

        let mut dims = Vec::with_capacity(num_vars);
        for variable in 0..num_vars {
            let token = next_token(&tokens, &mut cursor, "variable cardinality")?;
            let dimension = parse_usize(token, "variable cardinality")?;
            if dimension == 0 {
                return Err(format!("variable {variable} has cardinality zero"));
            }
            dims.push(dimension);
        }

        let num_factors = parse_usize(
            next_token(&tokens, &mut cursor, "number of factors")?,
            "number of factors",
        )?;

        // UAI lists *all* factor scopes first, then one value block per
        // factor.  Keeping those two phases separate is the key format detail.
        let mut scopes = Vec::with_capacity(num_factors);
        for factor_index in 0..num_factors {
            let arity = parse_usize(
                next_token(&tokens, &mut cursor, "factor arity")?,
                "factor arity",
            )?;
            if arity == 0 {
                return Err(format!("factor {factor_index} has arity zero"));
            }
            let mut vars = Vec::with_capacity(arity);
            for _ in 0..arity {
                let variable = parse_usize(
                    next_token(&tokens, &mut cursor, "factor scope variable")?,
                    "factor scope variable",
                )?;
                if variable >= num_vars {
                    return Err(format!(
                        "factor {factor_index} references variable {variable}, but the model has {num_vars} variables"
                    ));
                }
                if vars.contains(&variable) {
                    return Err(format!(
                        "factor {factor_index} repeats variable {variable} in its scope"
                    ));
                }
                vars.push(variable);
            }
            scopes.push(vars);
        }

        let mut factors = Vec::with_capacity(num_factors);
        for (factor_index, vars) in scopes.into_iter().enumerate() {
            let declared_count = parse_usize(
                next_token(&tokens, &mut cursor, "factor value count")?,
                "factor value count",
            )?;
            let expected_count: usize = vars.iter().map(|&v| dims[v]).product();
            if declared_count != expected_count {
                return Err(format!(
                    "factor {factor_index} declares {declared_count} values but scope {vars:?} requires {expected_count}"
                ));
            }

            let mut values = Vec::with_capacity(declared_count);
            for _ in 0..declared_count {
                let token = next_token(&tokens, &mut cursor, "factor value")?;
                let value = token.parse::<f64>().map_err(|error| {
                    format!("factor {factor_index} has invalid value {token:?}: {error}")
                })?;
                if !value.is_finite() {
                    return Err(format!(
                        "factor {factor_index} has non-finite value {value}"
                    ));
                }
                values.push(value);
            }
            factors.push(Factor { vars, values });
        }

        if cursor != tokens.len() {
            return Err(format!(
                "unexpected trailing token {:?} after {num_factors} factors",
                tokens[cursor]
            ));
        }

        Ok(Self { dims, factors })
    }

    /// Read and parse a UAI file.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read or parsed.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|error| format!("could not read {}: {error}", path.display()))?;
        Self::parse(&text)
    }

    /// Number of variables in the model.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.dims.len()
    }

    /// Total number of complete assignments.
    #[must_use]
    pub fn num_assignments(&self) -> usize {
        self.dims.iter().product()
    }

    /// Check that a variable ID exists.
    ///
    /// # Errors
    /// Returns an error when the ID is out of range.
    pub fn check_variable(&self, variable: usize) -> Result<(), String> {
        if variable < self.dims.len() {
            Ok(())
        } else {
            Err(format!(
                "variable {variable} is out of range for a model with {} variables",
                self.dims.len()
            ))
        }
    }
}

fn next_token<'a>(
    tokens: &'a [&'a str],
    cursor: &mut usize,
    description: &str,
) -> Result<&'a str, String> {
    let token = tokens
        .get(*cursor)
        .ok_or_else(|| format!("unexpected end of file while reading {description}"))?;
    *cursor += 1;
    Ok(token)
}

fn parse_usize(token: &str, description: &str) -> Result<usize, String> {
    token
        .parse::<usize>()
        .map_err(|error| format!("invalid {description} {token:?}: {error}"))
}

fn label(variable: usize) -> char {
    (b'a' + u8::try_from(variable).unwrap_or(0)) as char
}
