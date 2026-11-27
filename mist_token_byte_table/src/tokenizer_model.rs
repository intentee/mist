use std::collections::BTreeMap;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct TokenizerModel {
    pub vocab: BTreeMap<String, usize>,
}
