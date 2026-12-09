#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingLookupBufferArgument {
    GatherEmbeddingRowsEmbeddingRows,
    GatherEmbeddingRowsGatheredRows,
    GatherEmbeddingRowsTokenIds,
    GatherF32EmbeddingRowsEmbeddingRows,
    GatherF32EmbeddingRowsGatheredRows,
    GatherF32EmbeddingRowsTokenIds,
}
