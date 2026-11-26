use std::collections::BTreeSet;
use std::error::Error;

use mist_backend::backend::Backend;
use mist_engine_client::generation_receiver::GenerationReceiver;
use mist_incremental_text_decoder::incremental_text_decoder::IncrementalTextDecoder;
use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_outcome::GenerationOutcome;
use mist_inference_engine::token_generation::TokenGeneration;

use crate::generation_gateway_error::GenerationGatewayError;
use crate::streamed_token::StreamedToken;

pub struct GenerationStream<TTokenConstraintError> {
    pub generation_receiver: GenerationReceiver<TTokenConstraintError>,
    pub stop_token_ids: BTreeSet<u32>,
    pub text_decoder: IncrementalTextDecoder,
}

impl<TTokenConstraintError: Error> GenerationStream<TTokenConstraintError> {
    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a generation that failed, of an engine that failed during it, or of output that ends inside a character.
    pub async fn into_finish_reason<
        TBackend: Backend<Error: 'static>,
        TCompilerError: Error + 'static,
    >(
        self,
    ) -> Result<FinishReason, GenerationGatewayError<TBackend, TCompilerError, TTokenConstraintError>>
    {
        let Self {
            generation_receiver: GenerationReceiver { outcome, .. },
            text_decoder,
            ..
        } = self;

        outcome
            .await
            .map_err(GenerationGatewayError::EngineStoppedDuringGeneration)
            .and_then(|generation_outcome| match generation_outcome {
                GenerationOutcome::Failed { failure } => {
                    Err(GenerationGatewayError::GenerationFailed { failure })
                }
                GenerationOutcome::Finished { finish_reason } => text_decoder
                    .finish()
                    .map(|()| finish_reason)
                    .map_err(GenerationGatewayError::OutputNotDecodable),
            })
    }

    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::OutputNotDecodable`] when a generated token cannot be decoded.
    pub async fn next_token<TBackend: Backend<Error: 'static>, TCompilerError: Error + 'static>(
        &mut self,
    ) -> Option<
        Result<
            StreamedToken,
            GenerationGatewayError<TBackend, TCompilerError, TTokenConstraintError>,
        >,
    > {
        let stop_token_ids = &self.stop_token_ids;
        let text_decoder = &mut self.text_decoder;

        self.generation_receiver
            .token_generations
            .recv()
            .await
            .filter(
                |TokenGeneration {
                     generated_token: GeneratedToken { token_id, .. },
                     ..
                 }| !stop_token_ids.contains(token_id),
            )
            .map(
                |TokenGeneration {
                     generated_token,
                     completed_grammar_captures,
                 }| {
                    text_decoder
                        .push_token_id(generated_token.token_id)
                        .map(|decoded_token| StreamedToken {
                            generated_token,
                            decoded_token,
                            completed_grammar_captures,
                        })
                        .map_err(GenerationGatewayError::OutputNotDecodable)
                },
            )
    }
}
