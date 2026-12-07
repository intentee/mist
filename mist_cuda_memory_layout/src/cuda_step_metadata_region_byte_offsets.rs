#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepMetadataRegionByteOffsets {
    pub token_ids: usize,
    pub token_positions: usize,
    pub token_page_table_offsets: usize,
    pub readout_row_indices: usize,
    pub sequence_token_starts: usize,
    pub sequence_token_counts: usize,
    pub sequence_slots: usize,
    pub attention_query_tiles: usize,
    pub delta_rule_chunks: usize,
    pub convolution_token_chunks: usize,
    pub sequence_mid_segment_snapshot_starts: usize,
    pub sequence_mid_segment_snapshot_counts: usize,
    pub mid_segment_snapshot_token_counts_in_segment: usize,
    pub mid_segment_snapshot_fragment_addresses: usize,
    pub token_key_split_offsets: usize,
}
