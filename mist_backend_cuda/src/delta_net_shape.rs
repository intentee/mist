use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
    pub query_key_rows: NonZeroU32,
    pub value_rows: NonZeroU32,
}
