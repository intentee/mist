use thiserror::Error;

use mist_chat_prompt::chat_prompt_error::ChatPromptError;

/// Failures while encoding System-1 decision prompts or aggregating calibrated option probabilities.
#[derive(Debug, Error)]
pub enum DecisionCodecError {
    #[error("decision prompt could not be encoded into tokens")]
    ChatPromptEncoding(#[source] ChatPromptError),
    #[error("decision prompt could not be rendered: {reason}")]
    ChatPromptRendering { reason: String },
    #[error("branch permutation contains duplicate option index {index}")]
    DuplicatePermutationIndex { index: usize },
    #[error("label table provides only {provided} entries for {required} options")]
    InsufficientLabelEntries { provided: usize, required: usize },
    #[error("question {question_index} has fewer than two options ({option_count})")]
    InsufficientOptions {
        question_index: usize,
        option_count: usize,
    },
    #[error("tokenizer provides only {available} single-token option labels; at least 2 required")]
    InsufficientSingleTokenLabels { available: usize },
    #[error(
        "question {question_index} option_scores length {score_count} does not match option count {option_count}"
    )]
    InvalidOptionScoreCount {
        question_index: usize,
        score_count: usize,
        option_count: usize,
    },
    #[error("question {question_index} contains a non-finite option score")]
    NonFiniteOptionScore { question_index: usize },
    #[error("temperature must be finite and strictly positive")]
    InvalidTemperature,
    #[error("selected logit for token id {token_id} was not returned by backend")]
    MissingSelectedLogit { token_id: u32 },
    #[error("no permutation branches were supplied for aggregation")]
    NoBranches,
    #[error("decision request must contain at least one question")]
    NoQuestions,
    #[error("selected logit for token id {token_id} is non-finite")]
    NonFiniteLogit { token_id: u32 },
    #[error("branch permutation index {index} is out of range for option count {option_count}")]
    PermutationIndexOutOfRange { index: usize, option_count: usize },
    #[error("branch permutation length {order_length} does not match option count {option_count}")]
    PermutationLengthMismatch {
        order_length: usize,
        option_count: usize,
    },
    #[error(
        "question {question_index} requests {option_count} options; tokenizer supports at most {max_supported}"
    )]
    TooManyOptions {
        question_index: usize,
        option_count: usize,
        max_supported: usize,
    },
}
