use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetWidths {
    pub query_key: NonZeroU32,
    pub value: NonZeroU32,
    pub query_key_value: NonZeroU32,
}
