use std::collections::BTreeMap;

#[derive(Debug)]
pub enum ReferencePage {
    KvCells { token_ids: BTreeMap<u64, u32> },
    RecurrentState { token_ids: Vec<u32> },
}
