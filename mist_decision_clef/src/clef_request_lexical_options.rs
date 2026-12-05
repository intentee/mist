use std::collections::BTreeMap;

use crate::clef_lexical_option::ClefLexicalOption;

pub struct ClefRequestLexicalOptions<'fixed> {
    pub fixed: &'fixed BTreeMap<Vec<u32>, ClefLexicalOption>,
    pub computed: BTreeMap<Vec<u32>, ClefLexicalOption>,
    pub decoded_output_embedding_rows: BTreeMap<u32, Vec<f64>>,
}
