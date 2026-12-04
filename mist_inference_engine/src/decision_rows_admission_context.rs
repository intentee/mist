use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

#[derive(Clone, Debug)]
pub struct DecisionRowsAdmissionContext {
    pub(crate) embedding_row_count: u32,
    pub(crate) vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    pub(crate) tokens_per_kv_page: NonZeroUsize,
    pub(crate) fork_kv_page_count: usize,
}

impl DecisionRowsAdmissionContext {
    #[must_use]
    pub fn is(
        &self,
        Self {
            embedding_row_count,
            vocabulary_token_ids,
            tokens_per_kv_page,
            fork_kv_page_count,
        }: &Self,
    ) -> bool {
        self.embedding_row_count == *embedding_row_count
            && Arc::ptr_eq(&self.vocabulary_token_ids, vocabulary_token_ids)
            && self.tokens_per_kv_page == *tokens_per_kv_page
            && self.fork_kv_page_count == *fork_kv_page_count
    }
}
