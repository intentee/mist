use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MtpDraftReadout {
    pub allowed_token_mask: Option<Arc<AllowedTokenIdSet>>,
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
}
