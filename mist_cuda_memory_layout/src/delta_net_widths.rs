use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetWidths {
    pub query_or_key: NonZeroU32,
    pub value: NonZeroU32,
    pub queries_and_keys: NonZeroU32,
    pub queries_keys_values: NonZeroU32,
}
