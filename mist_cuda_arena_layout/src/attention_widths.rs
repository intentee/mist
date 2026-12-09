use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionWidths {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}
