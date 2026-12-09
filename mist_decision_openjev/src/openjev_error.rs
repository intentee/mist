use std::num::TryFromIntError;

use thiserror::Error;

use mist_chat_prompt::chat_prompt_error::ChatPromptError;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer_error::QwenChatPromptRendererError;
use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_request::decision_request_error::DecisionRequestError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum OpenJevError {
    #[error("the decision request is invalid")]
    DecisionRequestInvalid(#[source] DecisionRequestError),
    #[error("the label token {token_id} has no logit in the readout")]
    LabelLogitMissing { token_id: u32 },
    #[error("the label {letter} cannot be encoded")]
    LabelNotEncodable {
        letter: char,
        #[source]
        source: TokenizerError,
    },
    #[error("the label {letter} encodes to the tokens {token_ids:?}, not to exactly one token")]
    LabelNotSingleToken { letter: char, token_ids: Vec<u32> },
    #[error("the label {letter} encodes to the token {token_id} of an earlier label")]
    LabelTokenIdDuplicated { letter: char, token_id: u32 },
    #[error("a label token id does not fit in memory")]
    LabelTokenIdExceedsUsize(#[source] TryFromIntError),
    #[error("the {readout_vector_count} readout vectors of a question hold no logits")]
    LogitsVectorMissing { readout_vector_count: usize },
    #[error("OpenJev renders decision rows for no question")]
    RowsEmpty,
    #[error(
        "the question {question_name} has {option_count} options, but OpenJev reads at least {min_option_count}"
    )]
    OptionCountBelowMinimum {
        question_name: String,
        option_count: usize,
        min_option_count: usize,
    },
    #[error("the option {option_index} is outside its question")]
    OptionIndexOutsideQuestion { option_index: usize },
    #[error("the prompt of a question cannot be encoded")]
    PromptNotEncodable(#[source] ChatPromptError),
    #[error("the prompt of a question cannot be rendered")]
    PromptNotRenderable(#[source] QwenChatPromptRendererError),
    #[error("the question {question_index} is outside the decision request")]
    QuestionIndexOutsideRequest { question_index: usize },
    #[error("the scores of a question are invalid")]
    QuestionScoresInvalid(#[source] QuestionScoresError),
    #[error("{row_readout_count} row readouts were read for {row_count} rendered rows")]
    RowReadoutCountMismatch {
        row_readout_count: usize,
        row_count: usize,
    },
}
