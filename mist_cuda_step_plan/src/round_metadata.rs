use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_segment_chunk::segment_chunk::SegmentChunk;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundMetadata {
    pub token_ids: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub readout_row_indices: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_slots: Vec<u32>,
    pub attention_query_tiles: Vec<AttentionQueryTile>,
    pub delta_rule_chunks: Vec<SegmentChunk>,
    pub convolution_token_chunks: Vec<SegmentChunk>,
    pub sequence_mid_segment_snapshot_starts: Vec<u32>,
    pub sequence_mid_segment_snapshot_counts: Vec<u32>,
    pub mid_segment_snapshot_token_counts_in_segment: Vec<u32>,
    pub token_key_split_offsets: Vec<u32>,
}
