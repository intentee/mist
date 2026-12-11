use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 QSA kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4SparseAttentionBufferArgument {
    IndexQkRows,
    QueryNormWeight,
    KeyNormWeight,
    RotaryInvFreq,
    TokenPositions,
    IndexedQueries,
    CompressionTailStates,
    CompressedKeyPages,
    PageTables,
    SequenceSlots,
    SequencePageTableOffsets,
    SequenceTokenStarts,
    SequenceTokenCounts,
    SequencePastLengths,
    TokenPageTableOffsets,
    SelectedGroupCounts,
    SelectedGroupIndices,
    QueryGateRows,
    RawKeys,
    RawValues,
    PreparedQueries,
    GateOutput,
    KeyPages,
    ValuePages,
    AttentionOutput,
}

impl fmt::Display for Qwen4SparseAttentionBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::IndexQkRows => "qsa.index_qk_rows",
            Self::QueryNormWeight => "qsa.query_norm_weight",
            Self::KeyNormWeight => "qsa.key_norm_weight",
            Self::RotaryInvFreq => "qsa.rotary_inv_freq",
            Self::TokenPositions => "qsa.token_positions",
            Self::IndexedQueries => "qsa.indexed_queries",
            Self::CompressionTailStates => "qsa.compression_tail_states",
            Self::CompressedKeyPages => "qsa.compressed_key_pages",
            Self::PageTables => "qsa.page_tables",
            Self::SequenceSlots => "qsa.sequence_slots",
            Self::SequencePageTableOffsets => "qsa.sequence_page_table_offsets",
            Self::SequenceTokenStarts => "qsa.sequence_token_starts",
            Self::SequenceTokenCounts => "qsa.sequence_token_counts",
            Self::SequencePastLengths => "qsa.sequence_past_lengths",
            Self::TokenPageTableOffsets => "qsa.token_page_table_offsets",
            Self::SelectedGroupCounts => "qsa.selected_group_counts",
            Self::SelectedGroupIndices => "qsa.selected_group_indices",
            Self::QueryGateRows => "qsa.query_gate_rows",
            Self::RawKeys => "qsa.raw_keys",
            Self::RawValues => "qsa.raw_values",
            Self::PreparedQueries => "qsa.prepared_queries",
            Self::GateOutput => "qsa.gate_output",
            Self::KeyPages => "qsa.key_pages",
            Self::ValuePages => "qsa.value_pages",
            Self::AttentionOutput => "qsa.attention_output",
        })
    }
}
