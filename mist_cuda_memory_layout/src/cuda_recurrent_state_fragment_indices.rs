#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateFragmentIndices {
    pub convolution: u32,
    pub first_delta_rule_head: u32,
    pub first_open_chunk_rows: u32,
    pub first_open_chunk_keys: u32,
}
