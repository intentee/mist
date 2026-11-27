use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::clef_error::ClefError;
use crate::clef_option_payload::ClefOptionPayload;

pub struct ClefFieldTokenIds {
    pub allowed_options_heading: Vec<u32>,
    pub option_line_end: Vec<u32>,
    pub field_end: Vec<u32>,
    pub undescribed_affirmative_option: Vec<u32>,
    pub undescribed_negative_option: Vec<u32>,
}

impl ClefFieldTokenIds {
    pub fn new(memoizing_tokenizer: &mut MemoizingTokenizer) -> Result<Self, ClefError> {
        let mut encode = |text: &str| {
            memoizing_tokenizer
                .encode(text)
                .map_err(ClefError::FixedPromptTextNotEncodable)
        };

        ClefOptionPayload::affirmative_option("The proposition is true or the answer is yes.")
            .json()
            .and_then(|affirmative_option_json| {
                ClefOptionPayload::negative_option("The proposition is false or the answer is no.")
                    .json()
                    .and_then(|negative_option_json| {
                        encode("\nALLOWED OPTIONS:\n").and_then(|allowed_options_heading| {
                            encode("\n").and_then(|option_line_end| {
                                encode("END FIELD\n").and_then(|field_end| {
                                    encode(&affirmative_option_json).and_then(
                                        |undescribed_affirmative_option| {
                                            encode(&negative_option_json).map(
                                                |undescribed_negative_option| Self {
                                                    allowed_options_heading,
                                                    option_line_end,
                                                    field_end,
                                                    undescribed_affirmative_option,
                                                    undescribed_negative_option,
                                                },
                                            )
                                        },
                                    )
                                })
                            })
                        })
                    })
            })
    }
}
