use crate::openjev_chunk_scores::OpenJevChunkScores;

#[derive(Clone, Debug, PartialEq)]
pub enum OpenJevRowPurpose {
    WholeQuestion,
    Chunk,
    ChunkWinners {
        chunk_scores: Vec<OpenJevChunkScores>,
    },
}
