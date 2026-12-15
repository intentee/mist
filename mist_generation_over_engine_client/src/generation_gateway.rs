use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_continuous_batching_engine::output_constraint::OutputConstraint;
use mist_continuous_batching_engine::output_token::OutputToken;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_incremental_text_decoder::incremental_text_decoder::IncrementalTextDecoder;
use mist_incremental_text_decoder::incremental_text_decoder_error::IncrementalTextDecoderError;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::completed_generation::CompletedGeneration;
use crate::decoded_output::DecodedOutput;
use crate::generation_gateway_error::GenerationGatewayError;
use crate::generation_specification::GenerationSpecification;
use crate::generation_stream::GenerationStream;
use crate::generation_stream_ending::GenerationStreamEnding;
use crate::output_format::OutputFormat;
use crate::output_validation::OutputValidation;
use crate::prepared_generation::PreparedGeneration;
use crate::token_sampling::TokenSampling;
use crate::validation_outcome::ValidationOutcome;

type GatewayError<TBackend, TCompiler> = GenerationGatewayError<
    TBackend,
    <TCompiler as TokenConstraintCompiler>::Error,
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error,
>;

pub struct GenerationGateway<TBackend: Backend<Error: 'static>, TCompiler: TokenConstraintCompiler>
{
    pub engine_client: EngineClient<TBackend, TCompiler::TokenConstraint>,
    pub token_byte_table: Arc<TokenByteTable>,
    token_constraint_compiler_with_json_object_format:
        TokenConstraintCompilerWithJsonObjectFormat<TCompiler>,
}

impl<TBackend, TCompiler> GenerationGateway<TBackend, TCompiler>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
    TCompiler: TokenConstraintCompiler<
            TokenConstraint: Send + Sync + 'static,
            Error: Send + Sync + 'static,
        > + Send
        + Sync
        + 'static,
    <TCompiler::TokenConstraint as TokenConstraint>::Error: Send + Sync + 'static,
{
    #[must_use]
    pub const fn new(
        engine_client: EngineClient<TBackend, TCompiler::TokenConstraint>,
        token_constraint_compiler_with_json_object_format: TokenConstraintCompilerWithJsonObjectFormat<TCompiler>,
        token_byte_table: Arc<TokenByteTable>,
    ) -> Self {
        Self {
            engine_client,
            token_byte_table,
            token_constraint_compiler_with_json_object_format,
        }
    }

    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::OutputNotDecodable`] when unvalidated output, without its stop token, cannot be decoded into text and control tokens.
    pub fn decode_output(
        &self,
        output_tokens: &[GeneratedToken],
        validation_outcome: ValidationOutcome,
        ending: &GenerationEnding,
    ) -> Result<DecodedOutput, GatewayError<TBackend, TCompiler>> {
        match validation_outcome {
            ValidationOutcome::JsonSchemaValidated { text_pieces } => Ok(DecodedOutput {
                tokens: text_pieces
                    .into_iter()
                    .map(|completed_text| DecodedToken::Text { completed_text })
                    .collect(),
                trailing_text: None,
            }),
            ValidationOutcome::NotRequested => {
                self.decoded_tokens_for_ending(output_tokens, ending)
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a specification the engine cannot serve, of a generation that fails, or of output that fails its validation.
    pub async fn generate(
        &self,
        specification: GenerationSpecification,
    ) -> Result<CompletedGeneration, GatewayError<TBackend, TCompiler>> {
        let PreparedGeneration {
            generation_request,
            output_validation,
        } = self.prepare(specification, true)?;
        let mut generation_stream = self.submit(generation_request).await?;
        let generation_id = generation_stream.generation_receiver.generation_id;
        let mut output_tokens = Vec::new();
        let mut grammar_captures = Vec::new();

        while let Some(OutputToken {
            generated_token,
            completed_grammar_captures,
        }) = generation_stream
            .generation_receiver
            .output_tokens
            .recv()
            .await
        {
            output_tokens.push(generated_token);
            grammar_captures.extend(completed_grammar_captures);
        }

        generation_stream.into_ending().await.and_then(
            |GenerationStreamEnding { ending, .. }| {
                self.validate_output(&output_tokens, &output_validation)
                    .map(|validation_outcome| CompletedGeneration {
                        generation_id,
                        output_tokens,
                        grammar_captures,
                        ending,
                        validation_outcome,
                    })
            },
        )
    }

    #[must_use]
    pub const fn json_object_validator(&self) -> &JsonSchemaOutputValidator {
        self.token_constraint_compiler_with_json_object_format
            .json_object_validator()
    }

    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a specification the engine cannot serve.
    pub async fn stream(
        &self,
        specification: GenerationSpecification,
    ) -> Result<
        GenerationStream<<TCompiler::TokenConstraint as TokenConstraint>::Error>,
        GatewayError<TBackend, TCompiler>,
    > {
        let PreparedGeneration {
            generation_request, ..
        } = self.prepare(specification, false)?;

        self.submit(generation_request).await
    }

    fn decoded_text_pieces(
        &self,
        output_tokens: &[GeneratedToken],
    ) -> Result<Vec<String>, GatewayError<TBackend, TCompiler>> {
        let mut text_decoder = IncrementalTextDecoder::new(Arc::clone(&self.token_byte_table));

        output_tokens
            .iter()
            .map(|GeneratedToken { token_id, .. }| text_decoder.push_text_token_id(*token_id))
            .collect::<Result<Vec<String>, IncrementalTextDecoderError>>()
            .and_then(|decoded_tokens| text_decoder.finish().map(|()| decoded_tokens))
            .map_err(GenerationGatewayError::OutputNotDecodable)
    }

    fn decoded_tokens_for_ending(
        &self,
        output_tokens: &[GeneratedToken],
        ending: &GenerationEnding,
    ) -> Result<DecodedOutput, GatewayError<TBackend, TCompiler>> {
        let mut text_decoder = IncrementalTextDecoder::new(Arc::clone(&self.token_byte_table));

        output_tokens
            .iter()
            .map(|GeneratedToken { token_id, .. }| text_decoder.push_token_id(*token_id))
            .collect::<Result<Vec<DecodedToken>, IncrementalTextDecoderError>>()
            .and_then(|tokens| match ending {
                GenerationEnding::MaxGeneratedTokenCountReached => Ok(DecodedOutput {
                    tokens,
                    trailing_text: text_decoder.finish_lossy(),
                }),
                GenerationEnding::StopTokenGenerated { .. } => {
                    text_decoder.finish().map(|()| DecodedOutput {
                        tokens,
                        trailing_text: None,
                    })
                }
            })
            .map_err(GenerationGatewayError::OutputNotDecodable)
    }

    fn prepare(
        &self,
        GenerationSpecification {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids,
            single_use_token_ids,
            token_sampling,
            output_format,
            log_probability_request,
            explicit_snapshot_prefix_token_counts,
        }: GenerationSpecification,
        validate_output: bool,
    ) -> Result<PreparedGeneration<TCompiler::TokenConstraint>, GatewayError<TBackend, TCompiler>>
    {
        let sampler: Box<dyn TokenSampler + Send> = match token_sampling {
            TokenSampling::Greedy => Box::new(GreedySampler),
            TokenSampling::TopKTopP { parameters } => Box::new(
                TopKTopPSampler::new(parameters)
                    .map_err(GenerationGatewayError::SamplingParametersRejected)?,
            ),
        };
        let output_validation = if validate_output {
            match &output_format {
                OutputFormat::Constrained {
                    output_grammar: OutputGrammar::JsonSchema { schema },
                } => OutputValidation::JsonSchema {
                    validator: JsonSchemaOutputValidator::new(schema)
                        .map_err(GenerationGatewayError::JsonSchemaValidatorNotCompilable)?,
                },
                OutputFormat::JsonObject => OutputValidation::JsonSchema {
                    validator: self
                        .token_constraint_compiler_with_json_object_format
                        .json_object_validator()
                        .clone(),
                },
                OutputFormat::Constrained {
                    output_grammar:
                        OutputGrammar::Lark { .. } | OutputGrammar::RegularExpression { .. },
                }
                | OutputFormat::Unconstrained => OutputValidation::NotRequested,
            }
        } else {
            OutputValidation::NotRequested
        };
        let output_constraint = match output_format {
            OutputFormat::Constrained { output_grammar } => OutputConstraint::Constrained {
                token_constraint: self
                    .token_constraint_compiler_with_json_object_format
                    .token_constraint_compiler()
                    .compile(&output_grammar)
                    .map_err(GenerationGatewayError::OutputGrammarNotCompilable)?,
            },
            OutputFormat::JsonObject => OutputConstraint::Constrained {
                token_constraint: self
                    .token_constraint_compiler_with_json_object_format
                    .json_object_token_constraint()
                    .independent_copy(),
            },
            OutputFormat::Unconstrained => OutputConstraint::Unconstrained,
        };

        Ok(PreparedGeneration {
            generation_request: GenerationRequest {
                prompt_token_ids,
                max_generated_token_count,
                stop_token_ids,
                disallowed_token_ids,
                single_use_token_ids,
                sampler,
                output_constraint,
                log_probability_request,
                explicit_snapshot_prefix_token_counts,
            },
            output_validation,
        })
    }

    async fn submit(
        &self,
        generation_request: GenerationRequest<TCompiler::TokenConstraint>,
    ) -> Result<
        GenerationStream<<TCompiler::TokenConstraint as TokenConstraint>::Error>,
        GatewayError<TBackend, TCompiler>,
    > {
        self.engine_client
            .submit_generation(generation_request)
            .await
            .map(|generation_receiver| GenerationStream {
                generation_receiver,
                text_decoder: IncrementalTextDecoder::new(Arc::clone(&self.token_byte_table)),
            })
            .map_err(|engine_client_error| match engine_client_error {
                EngineClientError::SubmissionRejected(
                    InferenceEngineError::PromptTokenIdOutsideEmbedding {
                        token_id,
                        embedding_row_count,
                    },
                ) => GenerationGatewayError::PromptTokenIdOutsideTokenByteTable {
                    token_id,
                    token_count: embedding_row_count,
                },
                EngineClientError::SubmissionRejected(
                    InferenceEngineError::PromptTokenIdUnassigned { token_id },
                ) => GenerationGatewayError::PromptTokenIdUnassigned { token_id },
                EngineClientError::SubmissionRejected(inference_engine_error) => {
                    GenerationGatewayError::SubmissionRejected(inference_engine_error)
                }
                EngineClientError::EngineStopped(recv_error) => {
                    GenerationGatewayError::EngineStoppedBeforeSubmission(recv_error)
                }
            })
    }

    fn validate_output(
        &self,
        output_tokens: &[GeneratedToken],
        output_validation: &OutputValidation,
    ) -> Result<ValidationOutcome, GatewayError<TBackend, TCompiler>> {
        match output_validation {
            OutputValidation::JsonSchema { validator } => self
                .decoded_text_pieces(output_tokens)
                .and_then(|text_pieces| {
                    validator
                        .validate(&text_pieces.concat())
                        .map_err(GenerationGatewayError::OutputViolatesJsonSchema)
                        .map(|()| ValidationOutcome::JsonSchemaValidated { text_pieces })
                }),
            OutputValidation::NotRequested => Ok(ValidationOutcome::NotRequested),
        }
    }
}
