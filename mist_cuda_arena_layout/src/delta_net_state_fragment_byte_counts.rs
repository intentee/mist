#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetStateFragmentByteCounts {
    pub convolution: u64,
    pub delta_rule_head: u64,
    pub open_chunk_rows: u64,
    pub open_chunk_keys: u64,
}
