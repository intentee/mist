use crate::embedding_gather_format::EmbeddingGatherFormat;
use crate::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;

pub const EMBEDDING_LOOKUP_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
pub(crate) const GATHER_EMBEDDING_ROWS_FORMAT: EmbeddingGatherFormat = EmbeddingGatherFormat {
    embedding_element_bytes: size_of::<u16>(),
    embedding_rows_argument: EmbeddingLookupBufferArgument::GatherEmbeddingRowsEmbeddingRows,
    token_ids_argument: EmbeddingLookupBufferArgument::GatherEmbeddingRowsTokenIds,
    gathered_rows_argument: EmbeddingLookupBufferArgument::GatherEmbeddingRowsGatheredRows,
};
pub(crate) const GATHER_F32_EMBEDDING_ROWS_FORMAT: EmbeddingGatherFormat = EmbeddingGatherFormat {
    embedding_element_bytes: size_of::<f32>(),
    embedding_rows_argument: EmbeddingLookupBufferArgument::GatherF32EmbeddingRowsEmbeddingRows,
    token_ids_argument: EmbeddingLookupBufferArgument::GatherF32EmbeddingRowsTokenIds,
    gathered_rows_argument: EmbeddingLookupBufferArgument::GatherF32EmbeddingRowsGatheredRows,
};
