use std::error::Error as StdError;
use std::iter;
use std::sync::Arc;

use llguidance::Matcher;
use llguidance::ParserFactory;
use llguidance::api::TopLevelGrammar;
use llguidance::earley::SlicedBiasComputer;
use toktrie::ApproximateTokEnv;
use toktrie::InferenceCapabilities;
use toktrie::TokEnv;
use toktrie::TokRxInfo;
use toktrie::TokTrie;

use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;

use crate::llguidance_token_constraint::LlguidanceTokenConstraint;
use crate::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

pub struct LlguidanceTokenConstraintFactory {
    parser_factory: ParserFactory,
}

impl LlguidanceTokenConstraintFactory {
    /// # Errors
    ///
    /// Returns the [`LlguidanceTokenConstraintError`] of a vocabulary beyond 32-bit token ids, of an end-of-generation token id outside the vocabulary, or of a vocabulary that llguidance rejects.
    pub fn new(
        TokenByteTable { entries }: &TokenByteTable,
        end_of_generation_token_ids: &EndOfGenerationTokenIds,
    ) -> Result<Self, LlguidanceTokenConstraintError> {
        let eos_token_id = end_of_generation_token_ids.eos_token_id();
        let vocabulary_token_bytes: Vec<Vec<u8>> = entries
            .iter()
            .map(|token_bytes| match token_bytes {
                TokenBytes::Text { bytes, .. } => bytes.clone(),
                TokenBytes::Control { content } => iter::once(TokTrie::SPECIAL_TOKEN_MARKER)
                    .chain(content.bytes())
                    .collect(),
                TokenBytes::Unassigned => Vec::new(),
            })
            .collect();

        u32::try_from(vocabulary_token_bytes.len())
            .map_err(LlguidanceTokenConstraintError::VocabularyExceedsU32)
            .and_then(|vocabulary_size| {
                end_of_generation_token_ids
                    .all_token_ids()
                    .iter()
                    .find(|token_id| **token_id >= vocabulary_size)
                    .map_or(Ok(vocabulary_size), |&token_id| {
                        Err(
                            LlguidanceTokenConstraintError::EndOfGenerationTokenIdOutsideVocabulary {
                                token_id,
                                vocabulary_size,
                            },
                        )
                    })
            })
            .and_then(|vocabulary_size| {
                let token_environment: TokEnv = Arc::new(ApproximateTokEnv::new(
                    TokTrie::from(
                        &TokRxInfo::new(vocabulary_size, eos_token_id),
                        &vocabulary_token_bytes,
                    )
                    .with_eos_tokens(
                        &iter::once(eos_token_id)
                            .chain(
                                end_of_generation_token_ids
                                    .all_token_ids()
                                    .iter()
                                    .copied()
                                    .filter(|token_id| *token_id != eos_token_id),
                            )
                            .collect::<Vec<u32>>(),
                    ),
                ));

                ParserFactory::new(
                    &token_environment,
                    InferenceCapabilities::default(),
                    &SlicedBiasComputer::general_slices(),
                )
                .map_err(Box::<dyn StdError + Send + Sync>::from)
                .map_err(LlguidanceTokenConstraintError::ParserFactoryNotCreatable)
            })
            .map(|mut parser_factory| {
                parser_factory.quiet();

                Self { parser_factory }
            })
    }
}

impl TokenConstraintCompiler for LlguidanceTokenConstraintFactory {
    type TokenConstraint = LlguidanceTokenConstraint;
    type Error = LlguidanceTokenConstraintError;

    fn compile(
        &self,
        output_grammar: &OutputGrammar,
    ) -> Result<Self::TokenConstraint, Self::Error> {
        match output_grammar {
            OutputGrammar::Lark { source } => self
                .parser_factory
                .create_parser(TopLevelGrammar::from_lark(source.clone()))
                .map_err(Box::<dyn StdError + Send + Sync>::from)
                .map_err(LlguidanceTokenConstraintError::LarkGrammarNotCompilable),
            OutputGrammar::JsonSchema { schema } => self
                .parser_factory
                .create_parser(TopLevelGrammar::from_json_schema(schema.clone()))
                .map_err(Box::<dyn StdError + Send + Sync>::from)
                .map_err(LlguidanceTokenConstraintError::JsonSchemaNotCompilable),
            OutputGrammar::RegularExpression { pattern } => self
                .parser_factory
                .create_parser(TopLevelGrammar::from_regex(pattern))
                .map_err(Box::<dyn StdError + Send + Sync>::from)
                .map_err(LlguidanceTokenConstraintError::RegularExpressionNotCompilable),
        }
        .map(|token_parser| LlguidanceTokenConstraint {
            matcher: Matcher::new(Ok(token_parser)),
        })
    }
}
