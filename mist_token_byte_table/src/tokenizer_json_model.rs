use std::collections::BTreeMap;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct TokenizerJsonModel {
    pub vocab: BTreeMap<String, usize>,
}
