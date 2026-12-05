use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionRowsValidationContext {
    pub(crate) embedding_row_count: u32,
    pub(crate) vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    pub(crate) tokens_per_kv_page: NonZeroUsize,
    pub(crate) fork_kv_page_count: usize,
}
