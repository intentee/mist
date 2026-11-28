use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetWidths {
    pub queries_or_keys: NonZeroU32,
    pub values: NonZeroU32,
    pub queries_and_keys: NonZeroU32,
    pub queries_keys_values: NonZeroU32,
}
