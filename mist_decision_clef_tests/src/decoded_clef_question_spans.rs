use mist_decision_clef::clef_question_kind::ClefQuestionKind;
use mist_decision_clef::clef_question_spans::ClefQuestionSpans;
use mist_decision_clef::token_span::TokenSpan;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::tiny_clef_error::TinyClefError;

#[derive(Debug, Eq, PartialEq)]
pub struct DecodedClefQuestionSpans {
    pub kind: ClefQuestionKind,
    pub question_text: String,
    pub option_texts: Vec<String>,
    pub option_request_indices: Vec<usize>,
}

impl DecodedClefQuestionSpans {
    /// # Errors
    ///
    /// Returns the [`TinyClefError`] of a span outside the prompt tokens or tokens that cannot be decoded.
    pub fn decode(
        tokenizer: &ModelTokenizer,
        token_ids: &[u32],
        ClefQuestionSpans {
            kind,
            question_span,
            option_spans,
            option_request_indices,
        }: &ClefQuestionSpans,
    ) -> Result<Self, TinyClefError> {
        let decoded = |TokenSpan { start, end }: TokenSpan| {
            token_ids
                .get(start..end)
                .ok_or(TinyClefError::DecodedSpanOutsideTokens { start, end })
                .and_then(|span_token_ids| {
                    tokenizer
                        .decode(span_token_ids)
                        .map_err(TinyClefError::SpanNotDecodable)
                })
        };

        Ok(Self {
            kind: *kind,
            question_text: decoded(*question_span)?,
            option_texts: option_spans
                .iter()
                .map(|&span| decoded(span))
                .collect::<Result<Vec<String>, TinyClefError>>()?,
            option_request_indices: option_request_indices.clone(),
        })
    }
}
