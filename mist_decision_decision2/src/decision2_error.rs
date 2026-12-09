use std::io;
use std::num::ParseIntError;
use std::path::PathBuf;

use thiserror::Error;

use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_request::decision_request_error::DecisionRequestError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum Decision2Error {
    #[error("the {readout_vector_count} readout vectors hold no decision point vector")]
    DecisionPointVectorMissing { readout_vector_count: usize },
    #[error("the decision request is invalid")]
    DecisionRequestInvalid(#[source] DecisionRequestError),
    #[error("the decision head checkpoint cannot be loaded")]
    HeadCheckpointNotLoadable(#[source] SafetensorsCheckpointError),
    #[error(
        "{value_count} head tensor values were read for the {declared_tensor_count} tensors the head declares"
    )]
    HeadTensorValuesNotOnePerDeclaredTensor {
        declared_tensor_count: usize,
        value_count: usize,
    },
    #[error("the question {question_name} has empty instructions")]
    InstructionsEmpty { question_name: String },
    #[error(
        "the question {question_name} has {option_count} options, but Decision-2.0 scores {min_option_count} to {max_option_count}"
    )]
    OptionCountOutOfRange {
        question_name: String,
        option_count: usize,
        min_option_count: usize,
        max_option_count: usize,
    },
    #[error("an option cannot be serialized")]
    OptionNotSerializable(#[source] serde_json::Error),
    #[error("a fixed text of the Decision-2.0 prompt cannot be encoded")]
    FixedPromptTextNotEncodable(#[source] TokenizerError),
    #[error("the scores of a question are invalid")]
    QuestionScoresInvalid(#[source] QuestionScoresError),
    #[error("{row_readout_count} row readouts were read for {question_count} questions")]
    RowReadoutCountMismatch {
        row_readout_count: usize,
        question_count: usize,
    },
    #[error("the score bias file {} cannot be read", path.display())]
    ScoreBiasFileUnreadable {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the score bias file {} is not a dev2-score-bias-v1 document", path.display())]
    ScoreBiasFileUnparsable {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("the score bias declares the level count {level_count} twice")]
    ScoreBiasLevelCountDuplicated { level_count: usize },
    #[error("the score bias key {level_count_key} is not a canonical decimal level count")]
    ScoreBiasLevelCountNotCanonical { level_count_key: String },
    #[error("the score bias key {level_count_key} is not a decimal level count")]
    ScoreBiasLevelCountNotNumeric {
        level_count_key: String,
        #[source]
        source: ParseIntError,
    },
    #[error(
        "the score bias declares offsets for {level_count} levels, but score questions have {min_level_count} to {max_level_count} levels"
    )]
    ScoreBiasLevelCountOutOfRange {
        level_count: usize,
        min_level_count: usize,
        max_level_count: usize,
    },
    #[error("the score bias declares {offset_count} offsets for {level_count} levels")]
    ScoreBiasOffsetCountMismatch {
        level_count: usize,
        offset_count: usize,
    },
    #[error("the text of the decision request cannot be encoded")]
    TextNotEncodable(#[source] TokenizerError),
    #[error("a readout vector holds {actual_width} values where the head reads {expected_width}")]
    ReadoutVectorWidthMismatch {
        expected_width: usize,
        actual_width: usize,
    },
}
