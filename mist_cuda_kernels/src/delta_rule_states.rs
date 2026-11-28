use std::num::NonZeroU32;

use crate::recurrent_state_fragments::RecurrentStateFragments;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleStates {
    pub fragments: RecurrentStateFragments,
    pub value_head_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}
