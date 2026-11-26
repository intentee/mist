use thiserror::Error;

use mist_decision::decision_error::DecisionError;
use mist_lora_adapter::lora_adapter_error::LoraAdapterError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;

#[derive(Debug, Error)]
pub enum KevError {
    #[error("the Kev backbone has no decoder layout")]
    DecoderLayoutNotDerivable,
    #[error("the Kev adapter cannot be applied to the decoder of its backbone")]
    LoraAdapterNotApplicable(#[source] LoraAdapterError),
    #[error(
        "the LoRA targets of the adapter cannot be derived from the architecture's tensor schema"
    )]
    LoraTargetsNotDerivable,
    #[error("the answer to a question is invalid")]
    QuestionScoresInvalid(#[source] DecisionError),
    #[error("the decision request is invalid")]
    DecisionRequestInvalid(#[source] DecisionError),
    #[error("the head checkpoint holds the entry {key} more than once")]
    HeadCheckpointEntryDuplicated { key: String },
    #[error("the head checkpoint has no entry {key}")]
    HeadCheckpointEntryMissing { key: String },
    #[error("the head checkpoint entry {key} does not hold what the head consumes")]
    HeadCheckpointEntryMalformed { key: String },
    #[error("the head checkpoint holds the entry {key} that is neither consumed nor ignored")]
    HeadCheckpointEntryUnexpected { key: String },
    #[error("the head checkpoint cannot be read")]
    HeadCheckpointNotReadable(#[source] TorchCheckpointError),
    #[error("the head checkpoint does not hold a dict of entries")]
    HeadCheckpointRootNotADict,
    #[error("the head tensor {name} has the shape {actual:?}, not {expected:?}")]
    HeadTensorShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("the prompt marker {marker} is not one token of the vocabulary")]
    PromptMarkerNotInVocabulary {
        marker: String,
        #[source]
        source: TokenizerError,
    },
    #[error(
        "the question {question_name} has {option_count} options, but Kev scores at most {max_option_count}"
    )]
    QuestionOptionCountExceeded {
        question_name: String,
        option_count: usize,
        max_option_count: usize,
    },
    #[error("the {readout_vector_count} readout vectors hold no decision point vector")]
    DecisionPointVectorMissing { readout_vector_count: usize },
    #[error("{row_output_count} row outputs were read for {question_count} questions")]
    RowOutputCountMismatch {
        row_output_count: usize,
        question_count: usize,
    },
    #[error("the text of the decision request cannot be encoded")]
    TextNotEncodable(#[source] TokenizerError),
    #[error("the tokenizer of the checkpoint cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
