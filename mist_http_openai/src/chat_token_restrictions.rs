use std::collections::BTreeSet;
use std::sync::Arc;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChatTokenRestrictions {
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
    pub single_use_token_ids: BTreeSet<u32>,
}
