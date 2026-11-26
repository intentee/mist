use std::sync::Arc;

use serde_json::json;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_incremental_text_decoder::incremental_text_decoder::IncrementalTextDecoder;
use mist_incremental_text_decoder::incremental_text_decoder_error::IncrementalTextDecoderError;
use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_request::GenerationRequest;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_inference_engine::output_constraint::OutputConstraint;
use mist_inference_engine::token_generation::TokenGeneration;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::compiled_json_object_format::CompiledJsonObjectFormat;
use crate::completed_generation::CompletedGeneration;
use crate::generation_gateway_error::GenerationGatewayError;
use crate::generation_specification::GenerationSpecification;
use crate::generation_stream::GenerationStream;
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
    pub token_constraint_compiler: TCompiler,
    pub token_byte_table: Arc<TokenByteTable>,
    json_object_format: CompiledJsonObjectFormat<TCompiler::TokenConstraint>,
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
    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::JsonObjectValidatorNotCompilable`] or [`GenerationGatewayError::JsonObjectGrammarNotCompilable`] when the output format of JSON objects cannot be compiled.
    pub fn new(
        engine_client: EngineClient<TBackend, TCompiler::TokenConstraint>,
        token_constraint_compiler: TCompiler,
        token_byte_table: Arc<TokenByteTable>,
    ) -> Result<Self, GatewayError<TBackend, TCompiler>> {
        let json_object_schema = json!({"type": "object"});

        JsonSchemaOutputValidator::new(&json_object_schema)
            .map_err(GenerationGatewayError::JsonObjectValidatorNotCompilable)
            .and_then(|validator| {
                token_constraint_compiler
                    .compile(&OutputGrammar::JsonSchema {
                        schema: json_object_schema,
                    })
                    .map_err(GenerationGatewayError::JsonObjectGrammarNotCompilable)
                    .map(|token_constraint| CompiledJsonObjectFormat {
                        validator,
                        token_constraint,
                    })
            })
            .map(|json_object_format| Self {
                engine_client,
                token_constraint_compiler,
                token_byte_table,
                json_object_format,
            })
    }

    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::OutputNotDecodable`] when unvalidated output, without its stop token, cannot be decoded into text and control tokens.
    pub fn decode_output(
        &self,
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
        validation_outcome: ValidationOutcome,
    ) -> Result<Vec<DecodedToken>, GatewayError<TBackend, TCompiler>> {
        match validation_outcome {
            ValidationOutcome::JsonSchemaValidated { text_pieces } => Ok(text_pieces
                .into_iter()
                .map(|completed_text| DecodedToken::Text { completed_text })
                .collect()),
            ValidationOutcome::NotRequested => self.decoded_tokens(
                generated_tokens,
                finish_reason,
                IncrementalTextDecoder::push_token_id,
            ),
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
        } = self.prepare(specification)?;
        let mut generation_stream = self.submit(generation_request).await?;
        let generation_id = generation_stream.generation_receiver.generation_id;
        let mut generated_tokens = Vec::new();
        let mut grammar_captures = Vec::new();

        while let Some(token_generation) = generation_stream
            .generation_receiver
            .token_generations
            .recv()
            .await
        {
            match token_generation {
                TokenGeneration::Output {
                    generated_token,
                    completed_grammar_captures,
                } => {
                    generated_tokens.push(generated_token);
                    grammar_captures.extend(completed_grammar_captures);
                }
                TokenGeneration::Stop { generated_token } => generated_tokens.push(generated_token),
            }
        }

        generation_stream
            .into_finish_reason()
            .await
            .and_then(|finish_reason| {
                self.validate_output(&generated_tokens, finish_reason, &output_validation)
                    .map(|validation_outcome| CompletedGeneration {
                        generation_id,
                        generated_tokens,
                        grammar_captures,
                        finish_reason,
                        validation_outcome,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a specification the engine cannot serve, or [`GenerationGatewayError::JsonSchemaOutputNotStreamable`] for output that must be validated before it is returned.
    pub async fn stream(
        &self,
        specification: GenerationSpecification,
    ) -> Result<
        GenerationStream<<TCompiler::TokenConstraint as TokenConstraint>::Error>,
        GatewayError<TBackend, TCompiler>,
    > {
        let PreparedGeneration {
            generation_request,
            output_validation,
        } = self.prepare(specification)?;

        match output_validation {
            OutputValidation::JsonSchema { .. } => {
                Err(GenerationGatewayError::JsonSchemaOutputNotStreamable)
            }
            OutputValidation::NotRequested => self.submit(generation_request).await,
        }
    }

    fn decoded_tokens<TDecodedToken>(
        &self,
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
        decode: fn(
            &mut IncrementalTextDecoder,
            u32,
        ) -> Result<TDecodedToken, IncrementalTextDecoderError>,
    ) -> Result<Vec<TDecodedToken>, GatewayError<TBackend, TCompiler>> {
        let mut text_decoder = IncrementalTextDecoder::new(Arc::clone(&self.token_byte_table));

        Self::output_tokens(generated_tokens, finish_reason)
            .map(|GeneratedToken { token_id, .. }| decode(&mut text_decoder, *token_id))
            .collect::<Result<Vec<TDecodedToken>, IncrementalTextDecoderError>>()
            .and_then(|decoded_tokens| text_decoder.finish().map(|()| decoded_tokens))
            .map_err(GenerationGatewayError::OutputNotDecodable)
    }

    fn output_tokens(
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
    ) -> impl Iterator<Item = &GeneratedToken> {
        let stop_token_count = usize::from(finish_reason == FinishReason::StopTokenGenerated);

        generated_tokens
            .iter()
            .take(generated_tokens.len().saturating_sub(stop_token_count))
    }

    fn prepare(
        &self,
        GenerationSpecification {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            token_sampling,
            output_format,
            log_probability_request,
        }: GenerationSpecification,
    ) -> Result<PreparedGeneration<TCompiler::TokenConstraint>, GatewayError<TBackend, TCompiler>>
    {
        let sampler: Box<dyn TokenSampler + Send> = match token_sampling {
            TokenSampling::Greedy => Box::new(GreedySampler),
            TokenSampling::TopKTopP { parameters } => Box::new(
                TopKTopPSampler::new(parameters)
                    .map_err(GenerationGatewayError::SamplingParametersRejected)?,
            ),
        };
        let output_validation = match &output_format {
            OutputFormat::Constrained {
                output_grammar: OutputGrammar::JsonSchema { schema },
            } => OutputValidation::JsonSchema {
                validator: JsonSchemaOutputValidator::new(schema)
                    .map_err(GenerationGatewayError::JsonSchemaValidatorNotCompilable)?,
            },
            OutputFormat::JsonObject => OutputValidation::JsonSchema {
                validator: self.json_object_format.validator.clone(),
            },
            OutputFormat::Constrained {
                output_grammar: OutputGrammar::Lark { .. } | OutputGrammar::RegularExpression { .. },
            }
            | OutputFormat::Unconstrained => OutputValidation::NotRequested,
        };
        let output_constraint = match output_format {
            OutputFormat::Constrained { output_grammar } => OutputConstraint::Constrained {
                token_constraint: self
                    .token_constraint_compiler
                    .compile(&output_grammar)
                    .map_err(GenerationGatewayError::OutputGrammarNotCompilable)?,
            },
            OutputFormat::JsonObject => OutputConstraint::Constrained {
                token_constraint: self.json_object_format.token_constraint.independent_copy(),
            },
            OutputFormat::Unconstrained => OutputConstraint::Unconstrained,
        };

        Ok(PreparedGeneration {
            generation_request: GenerationRequest {
                prompt_token_ids,
                max_generated_token_count,
                stop_token_ids,
                sampler,
                output_constraint,
                log_probability_request,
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
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
        output_validation: &OutputValidation,
    ) -> Result<ValidationOutcome, GatewayError<TBackend, TCompiler>> {
        match output_validation {
            OutputValidation::JsonSchema { validator } => self
                .decoded_tokens(
                    generated_tokens,
                    finish_reason,
                    IncrementalTextDecoder::push_text_token_id,
                )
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
