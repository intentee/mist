use std::collections::BTreeMap;

use crate::clef_option_lexical_vectors::ClefOptionLexicalVectors;

pub struct ClefRequestLexicalVectors<'fixed> {
    pub fixed: &'fixed BTreeMap<Vec<u32>, ClefOptionLexicalVectors>,
    pub of_request: BTreeMap<Vec<u32>, ClefOptionLexicalVectors>,
    pub decoded_output_embedding_rows: BTreeMap<u32, Vec<f64>>,
}
