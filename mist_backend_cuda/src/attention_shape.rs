use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionShape {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub query_rows: NonZeroU32,
    pub key_value_rows: NonZeroU32,
    pub query_elements: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}
