use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

use crate::clef_error::ClefError;
use crate::clef_option_payload::ClefOptionPayload;

pub struct ClefFieldTokenIds {
    pub allowed_options_heading: Vec<u32>,
    pub option_line_end: Vec<u32>,
    pub field_end: Vec<u32>,
    pub undescribed_yes_option: Vec<u32>,
    pub undescribed_no_option: Vec<u32>,
}

impl ClefFieldTokenIds {
    pub fn new(memoizing_tokenizer: &mut MemoizingTokenizer) -> Result<Self, ClefError> {
        let mut encode = |text: &str| {
            memoizing_tokenizer
                .encode(text)
                .map_err(ClefError::FixedPromptTextNotEncodable)
        };

        ClefOptionPayload::yes_option("The proposition is true or the answer is yes.")
            .json()
            .and_then(|yes_option_json| {
                ClefOptionPayload::no_option("The proposition is false or the answer is no.")
                    .json()
                    .and_then(|no_option_json| {
                        encode("\nALLOWED OPTIONS:\n").and_then(|allowed_options_heading| {
                            encode("\n").and_then(|option_line_end| {
                                encode("END FIELD\n").and_then(|field_end| {
                                    encode(&yes_option_json).and_then(|undescribed_yes_option| {
                                        encode(&no_option_json).map(|undescribed_no_option| Self {
                                            allowed_options_heading,
                                            option_line_end,
                                            field_end,
                                            undescribed_yes_option,
                                            undescribed_no_option,
                                        })
                                    })
                                })
                            })
                        })
                    })
            })
    }
}
