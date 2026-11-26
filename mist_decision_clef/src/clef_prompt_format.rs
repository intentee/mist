use std::slice;

use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::text_piece::TextPiece;

use crate::clef_error::ClefError;
use crate::clef_field_token_ids::ClefFieldTokenIds;
use crate::clef_prompt_markers::ClefPromptMarkers;
use crate::clef_prompt_piece::ClefPromptPiece;

pub struct ClefPromptFormat {
    pub prefix_token_ids: Vec<u32>,
    pub schema_fields_heading_token_ids: Vec<u32>,
    pub suffix_token_ids: Vec<u32>,
    pub field: ClefFieldTokenIds,
}

impl ClefPromptFormat {
    pub fn new(tokenizer: &ModelTokenizer) -> Result<Self, ClefError> {
        let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
        let text = |text: &str| ClefPromptPiece::Structure(TextPiece::Unencoded(text.to_owned()));

        ClefPromptMarkers::from_tokenizer(tokenizer).and_then(
            |ClefPromptMarkers {
                 message_start,
                 message_end,
                 think_start,
                 think_end,
             }| {
                Self::encoded(
                    &mut memoizing_tokenizer,
                    &[
                        Self::marker(&message_start),
                        text(
                            "system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.",
                        ),
                        Self::marker(&message_end),
                        text("\n"),
                        Self::marker(&message_start),
                        text("user\nSTATE:\n"),
                    ],
                )
                .and_then(|prefix_token_ids| {
                    Self::encoded(&mut memoizing_tokenizer, &[text("\n\nSCHEMA FIELDS:\n")])
                        .and_then(|schema_fields_heading_token_ids| {
                            Self::encoded(
                                &mut memoizing_tokenizer,
                                &[
                                    text("\n"),
                                    Self::marker(&message_end),
                                    text("\n"),
                                    Self::marker(&message_start),
                                    text("assistant\n"),
                                    Self::marker(&think_start),
                                    text("\n\n"),
                                    Self::marker(&think_end),
                                    text("\n\nJOINT SCHEMA DECISIONS:"),
                                ],
                            )
                            .and_then(|suffix_token_ids| {
                                ClefFieldTokenIds::new(&mut memoizing_tokenizer).map(|field| Self {
                                    prefix_token_ids,
                                    schema_fields_heading_token_ids,
                                    suffix_token_ids,
                                    field,
                                })
                            })
                        })
                })
            },
        )
    }

    fn encoded(
        memoizing_tokenizer: &mut MemoizingTokenizer,
        pieces: &[ClefPromptPiece],
    ) -> Result<Vec<u32>, ClefError> {
        pieces
            .iter()
            .map(|piece| {
                piece.token_ids(memoizing_tokenizer, ClefError::FixedPromptTextNotEncodable)
            })
            .collect::<Result<Vec<Vec<u32>>, ClefError>>()
            .map(|piece_token_ids| piece_token_ids.concat())
    }

    const fn marker(token_id: &u32) -> ClefPromptPiece<'_> {
        ClefPromptPiece::Structure(TextPiece::Encoded(slice::from_ref(token_id)))
    }
}

#[cfg(test)]
mod tests {
    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer::model_tokenizer::ModelTokenizer;
    use mist_tokenizer::tokenizer_error::TokenizerError;
    use mist_tokenizer_json::tokenizer_json::TokenizerJson;

    use super::ClefPromptFormat;
    use crate::clef_error::ClefError;

    #[test]
    fn clef_prompt_format_with_a_tokenizer_that_cannot_encode_its_fixed_text_fails() {
        assert!(matches!(
            ClefPromptFormat::new(
                &ModelTokenizer::new(&TokenizerJson::read(&tiny_tokenizer_path()).unwrap())
                    .unwrap()
            ),
            Err(ClefError::FixedPromptTextNotEncodable(
                TokenizerError::TextNotRepresentable { .. }
            ))
        ));
    }
}
