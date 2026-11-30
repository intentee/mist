#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetStateFragmentByteCounts {
    pub convolution: usize,
    pub delta_rule_head: usize,
    pub open_chunk_rows: usize,
    pub open_chunk_keys: usize,
}
