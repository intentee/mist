use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_incremental_text_decoder::incremental_text_decoder::IncrementalTextDecoder;
use mist_incremental_text_decoder::incremental_text_decoder_error::IncrementalTextDecoderError;
use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_request::GenerationRequest;
use mist_inference_engine::output_constraint::OutputConstraint;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint::grammar_capture::GrammarCapture;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::completed_generation::CompletedGeneration;
use crate::generation_gateway_error::GenerationGatewayError;
use crate::generation_specification::GenerationSpecification;
use crate::generation_stream::GenerationStream;
use crate::grammar_replay::GrammarReplay;
use crate::output_format::OutputFormat;
use crate::output_validation::OutputValidation;
use crate::prepared_generation::PreparedGeneration;
use crate::token_sampling::TokenSampling;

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
}

impl<TBackend, TCompiler> GenerationGateway<TBackend, TCompiler>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
    TCompiler: TokenConstraintCompiler<TokenConstraint: Send + 'static, Error: Send + Sync + 'static>
        + Send
        + Sync
        + 'static,
    <TCompiler::TokenConstraint as TokenConstraint>::Error: Send + Sync + 'static,
{
    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::OutputNotDecodable`] when the output, without its stop token, cannot be decoded into text and control tokens.
    pub fn decode_output(
        &self,
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
    ) -> Result<Vec<DecodedToken>, GatewayError<TBackend, TCompiler>> {
        self.decoded_tokens(
            generated_tokens,
            finish_reason,
            IncrementalTextDecoder::push_token_id,
        )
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

        while let Some(generated_token) = generation_stream
            .generation_receiver
            .generated_tokens
            .recv()
            .await
        {
            generated_tokens.push(generated_token);
        }

        generation_stream
            .into_finish_reason()
            .await
            .and_then(|finish_reason| {
                self.validate_output(&generated_tokens, finish_reason, &output_validation)
                    .map(|()| CompletedGeneration {
                        generation_id,
                        generated_tokens,
                        finish_reason,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::OutputGrammarNotCompilable`] when the grammar cannot be compiled into a token constraint.
    pub fn grammar_replay(
        &self,
        output_grammar: &OutputGrammar,
    ) -> Result<GrammarReplay<TCompiler::TokenConstraint>, GatewayError<TBackend, TCompiler>> {
        self.token_constraint_compiler
            .compile(output_grammar)
            .map(|token_constraint| GrammarReplay { token_constraint })
            .map_err(GenerationGatewayError::OutputGrammarNotCompilable)
    }

    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a grammar that cannot be compiled, or that rejects the output it constrained.
    pub fn replay_grammar_captures(
        &self,
        output_grammar: &OutputGrammar,
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
    ) -> Result<Vec<GrammarCapture>, GatewayError<TBackend, TCompiler>> {
        self.grammar_replay(output_grammar)
            .and_then(|mut grammar_replay| {
                Self::output_tokens(generated_tokens, finish_reason)
                    .try_for_each(|GeneratedToken { token_id, .. }| {
                        grammar_replay.push_token_id(*token_id)
                    })
                    .map(|()| grammar_replay.token_constraint.captures())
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
            OutputValidation::Unvalidated => self.submit(generation_request).await,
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

    fn output_text(
        &self,
        generated_tokens: &[GeneratedToken],
        finish_reason: FinishReason,
    ) -> Result<String, GatewayError<TBackend, TCompiler>> {
        self.decoded_tokens(
            generated_tokens,
            finish_reason,
            IncrementalTextDecoder::push_text_token_id,
        )
        .map(|text_pieces| text_pieces.concat())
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
        self.validate_prompt_token_ids(&prompt_token_ids)?;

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
            OutputFormat::Constrained {
                output_grammar: OutputGrammar::Lark { .. } | OutputGrammar::RegularExpression { .. },
            }
            | OutputFormat::Unconstrained => OutputValidation::Unvalidated,
        };
        let output_constraint = match output_format {
            OutputFormat::Constrained { output_grammar } => OutputConstraint::Constrained {
                token_constraint: self
                    .token_constraint_compiler
                    .compile(&output_grammar)
                    .map_err(GenerationGatewayError::OutputGrammarNotCompilable)?,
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
        let stop_token_ids = generation_request.stop_token_ids.clone();

        self.engine_client
            .submit_generation(generation_request)
            .await
            .map(|generation_receiver| GenerationStream {
                generation_receiver,
                stop_token_ids,
                text_decoder: IncrementalTextDecoder::new(Arc::clone(&self.token_byte_table)),
            })
            .map_err(|engine_client_error| match engine_client_error {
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
    ) -> Result<(), GatewayError<TBackend, TCompiler>> {
        match output_validation {
            OutputValidation::JsonSchema { validator } => self
                .output_text(generated_tokens, finish_reason)
                .and_then(|output_text| {
                    validator
                        .validate(&output_text)
                        .map_err(GenerationGatewayError::OutputViolatesJsonSchema)
                }),
            OutputValidation::Unvalidated => Ok(()),
        }
    }

    fn validate_prompt_token_ids(
        &self,
        prompt_token_ids: &[u32],
    ) -> Result<(), GatewayError<TBackend, TCompiler>> {
        prompt_token_ids.iter().try_for_each(|&token_id| {
            self.token_byte_table
                .token_bytes(token_id)
                .map_err(GenerationGatewayError::PromptTokenIdOutsideTokenByteTable)
                .and_then(|token_bytes| match token_bytes {
                    TokenBytes::Control { .. } | TokenBytes::Text { .. } => Ok(()),
                    TokenBytes::Unassigned => {
                        Err(GenerationGatewayError::PromptTokenIdUnassigned { token_id })
                    }
                })
        })
    }
}
