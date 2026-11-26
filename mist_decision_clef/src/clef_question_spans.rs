use crate::clef_question_kind::ClefQuestionKind;
use crate::token_span::TokenSpan;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClefQuestionSpans {
    pub kind: ClefQuestionKind,
    pub question_span: TokenSpan,
    pub option_spans: Vec<TokenSpan>,
    pub option_request_indices: Vec<usize>,
}
