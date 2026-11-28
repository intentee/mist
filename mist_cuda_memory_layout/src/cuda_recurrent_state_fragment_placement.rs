#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateFragmentPlacement {
    pub ordinal_among_recurrent_state_pages: u32,
    pub byte_offset_in_kv_page: u64,
}
