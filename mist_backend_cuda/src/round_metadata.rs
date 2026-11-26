#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundMetadata {
    pub token_ids: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub token_key_value_slots: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub readout_row_indices: Vec<u32>,
    pub page_table: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_state_slots: Vec<u32>,
}
