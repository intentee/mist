use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 QSA kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4SparseAttentionBufferArgument {
    AttentionGateRows,
    AttentionOutput,
    CompressedKeyPages,
    CompressionTailStates,
    IndexQkRows,
    IndexerKeyNormWeight,
    IndexerQueryNormWeight,
    KeyNormWeight,
    KeyPages,
    PageTables,
    PreparedIndexerQueries,
    PreparedQueries,
    QueryGateRows,
    QueryNormWeight,
    RawKeys,
    RawValues,
    RotaryInvFreq,
    SelectedKeyBlockCounts,
    SelectedKeyBlockIndices,
    SequencePageTableOffsets,
    SequencePastLengths,
    SequenceSlots,
    SequenceTokenCounts,
    SequenceTokenStarts,
    SplitKScratch,
    TokenPageTableOffsets,
    TokenPositions,
    ValuePages,
}

impl fmt::Display for Qwen4SparseAttentionBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::AttentionGateRows => "sparse_attention.attention_gate_rows",
            Self::AttentionOutput => "sparse_attention.attention_output",
            Self::CompressedKeyPages => "sparse_attention.compressed_key_pages",
            Self::CompressionTailStates => "sparse_attention.compression_tail_states",
            Self::IndexQkRows => "sparse_attention.index_qk_rows",
            Self::IndexerKeyNormWeight => "sparse_attention.indexer_key_norm_weight",
            Self::IndexerQueryNormWeight => "sparse_attention.indexer_query_norm_weight",
            Self::KeyNormWeight => "sparse_attention.key_norm_weight",
            Self::KeyPages => "sparse_attention.key_pages",
            Self::PageTables => "sparse_attention.page_tables",
            Self::PreparedIndexerQueries => "sparse_attention.prepared_indexer_queries",
            Self::PreparedQueries => "sparse_attention.prepared_queries",
            Self::QueryGateRows => "sparse_attention.query_gate_rows",
            Self::QueryNormWeight => "sparse_attention.query_norm_weight",
            Self::RawKeys => "sparse_attention.raw_keys",
            Self::RawValues => "sparse_attention.raw_values",
            Self::RotaryInvFreq => "sparse_attention.rotary_inv_freq",
            Self::SelectedKeyBlockCounts => "sparse_attention.selected_key_block_counts",
            Self::SelectedKeyBlockIndices => "sparse_attention.selected_key_block_indices",
            Self::SequencePageTableOffsets => "sparse_attention.sequence_page_table_offsets",
            Self::SequencePastLengths => "sparse_attention.sequence_past_lengths",
            Self::SequenceSlots => "sparse_attention.sequence_slots",
            Self::SequenceTokenCounts => "sparse_attention.sequence_token_counts",
            Self::SequenceTokenStarts => "sparse_attention.sequence_token_starts",
            Self::SplitKScratch => "sparse_attention.split_k_scratch",
            Self::TokenPageTableOffsets => "sparse_attention.token_page_table_offsets",
            Self::TokenPositions => "sparse_attention.token_positions",
            Self::ValuePages => "sparse_attention.value_pages",
        })
    }
}
