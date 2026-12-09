use std::num::TryFromIntError;

use thiserror::Error;

use mist_chat_prompt::chat_prompt_error::ChatPromptError;
use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_head_program_ir::readout_program_error::ReadoutProgramError;
use mist_decision_request::decision_request_error::DecisionRequestError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum ClefError {
    #[error(
        "an attention projection of the head does not hold three blocks of {block_length} values"
    )]
    AttentionProjectionNotThreeBlocks { block_length: usize },
    #[error("the decision request is invalid")]
    DecisionRequestInvalid(#[source] DecisionRequestError),
    #[error("a fixed text of the Clef prompt cannot be encoded")]
    FixedPromptTextNotEncodable(#[source] TokenizerError),
    #[error("the joint head checkpoint cannot be loaded")]
    HeadCheckpointNotLoadable(#[source] SafetensorsCheckpointError),
    #[error("the bytes of the head tensor {name} cannot be decoded")]
    HeadTensorBytesNotDecodable { name: String },
    #[error("the host rows of the head tensor {name} span more bytes than 64 bits count")]
    HeadTensorRowsByteCountOverflow { name: String },
    #[error(
        "the head width {width} is not divisible by its {attention_head_count} attention heads"
    )]
    WidthNotDivisibleByAttentionHeadCount {
        width: u16,
        attention_head_count: u16,
    },
    #[error("the head tensor {name} is missing from the head checkpoint")]
    HeadTensorMissing { name: String },
    #[error(
        "{value_count} head tensor values were taken for the {declared_tensor_count} tensors the head declares"
    )]
    HeadTensorValuesNotOnePerDeclaredTensor {
        declared_tensor_count: usize,
        value_count: usize,
    },
    #[error("the decision readout holds no hidden states")]
    HiddenStatesMissing,
    #[error("the hidden size of the architecture does not fit in memory")]
    HiddenSizeExceedsUsize(#[source] TryFromIntError),
    #[error("a chat marker of the Clef prompt is not in the vocabulary")]
    MarkerNotInVocabulary(#[source] ChatPromptError),
    #[error("a mean was taken over no vectors")]
    MeanOverNoVectors,
    #[error("an option cannot be serialized")]
    OptionNotSerializable(#[source] serde_json::Error),
    #[error("the output embeddings cannot be loaded")]
    OutputEmbeddingsNotLoadable(#[source] SafetensorsCheckpointError),
    #[error("the output embedding tensor is not in the checkpoint")]
    OutputEmbeddingTensorNotLocated(#[source] SafetensorsCheckpointError),
    #[error("the output embeddings hold no row for the token {token_id}")]
    OutputEmbeddingRowMissing { token_id: u32 },
    #[error("the byte length of an output embedding row does not fit in 64 bits")]
    OutputEmbeddingRowByteLengthOverflow,
    #[error("the readout program of the joint head layout is not valid")]
    ReadoutProgramNotValid(#[source] ReadoutProgramError),
    #[error("the width of the joint head's readout vectors does not fit in memory")]
    ReadoutWidthExceedsUsize(#[source] TryFromIntError),
    #[error(
        "a readout vector of the joint head holds {actual_width} values, not the {expected_width} its readout program returns"
    )]
    ReadoutVectorWidthMismatch {
        expected_width: usize,
        actual_width: usize,
    },
    #[error("the question {question_name} renders its instructions to no tokens")]
    QuestionSpanEmpty { question_name: String },
    #[error("the scores of a question are invalid")]
    QuestionScoresInvalid(#[source] QuestionScoresError),
    #[error(
        "the question type embedding of the head does not hold three blocks of {block_length} values"
    )]
    QuestionTypeEmbeddingNotThreeBlocks { block_length: usize },
    #[error("{row_readout_count} row readouts were read, but Clef reads exactly one")]
    RowReadoutCountMismatch { row_readout_count: usize },
    #[error("the tokens {start}..{end} lie outside the {hidden_state_count} hidden states")]
    SpanOutsideHiddenStates {
        start: usize,
        end: usize,
        hidden_state_count: usize,
    },
    #[error("a span holds more tokens than 32 bits count")]
    SpanLengthExceedsU32(#[source] TryFromIntError),
    #[error("a token id of the prompt does not fit in memory")]
    TokenIdExceedsUsize(#[source] TryFromIntError),
    #[error("the tokens {start}..{end} lie outside the {token_count} prompt tokens")]
    SpanOutsideTokenIds {
        start: usize,
        end: usize,
        token_count: usize,
    },
    #[error("the text of the decision request cannot be encoded")]
    TextNotEncodable(#[source] TokenizerError),
}
