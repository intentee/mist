use std::collections::BTreeSet;

#[must_use]
pub fn tiny_end_of_generation_token_ids() -> BTreeSet<u32> {
    BTreeSet::from([27, 31])
}
