use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetWidths {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
}
