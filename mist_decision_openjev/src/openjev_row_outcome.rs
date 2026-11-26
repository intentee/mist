use mist_decision::question_scores::QuestionScores;

use crate::openjev_chunk_scores::OpenJevChunkScores;

pub enum OpenJevRowOutcome {
    QuestionScored {
        question_index: usize,
        question_scores: QuestionScores,
    },
    ChunkScored {
        question_index: usize,
        chunk_scores: OpenJevChunkScores,
    },
}
