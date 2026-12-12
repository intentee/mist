#[derive(Clone, Copy, Debug)]
pub struct GdnLayerFragmentOffsets {
    pub conv: u32,
    pub first_value_head: u32,
    pub first_open_chunk_rows: u32,
    pub first_open_chunk_keys: u32,
}
