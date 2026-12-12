use std::error::Error;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::output_token::OutputToken;
use mist_engine_client::generation_receiver::GenerationReceiver;
use mist_incremental_text_decoder::incremental_text_decoder::IncrementalTextDecoder;

use crate::generation_gateway_error::GenerationGatewayError;
use crate::generation_stream_ending::GenerationStreamEnding;
use crate::streamed_token::StreamedToken;

pub struct GenerationStream<TTokenConstraintError> {
    pub generation_receiver: GenerationReceiver<TTokenConstraintError>,
    pub text_decoder: IncrementalTextDecoder,
}

impl<TTokenConstraintError: Error> GenerationStream<TTokenConstraintError> {
    /// # Errors
    ///
    /// Returns the [`GenerationGatewayError`] of a generation that failed, of an engine that failed during it, or of stop-terminated output that ends inside a character.
    pub async fn into_ending<TBackend: Backend<Error: 'static>, TCompilerError: Error + 'static>(
        self,
    ) -> Result<
        GenerationStreamEnding,
        GenerationGatewayError<TBackend, TCompilerError, TTokenConstraintError>,
    > {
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
                GenerationOutcome::Finished { ending } => match ending {
                    GenerationEnding::MaxGeneratedTokenCountReached => Ok(GenerationStreamEnding {
                        ending,
                        trailing_text: text_decoder.finish_lossy_on_truncation(),
                    }),
                    GenerationEnding::StopTokenGenerated { .. } => text_decoder
                        .finish()
                        .map(|()| GenerationStreamEnding {
                            ending,
                            trailing_text: None,
                        })
                        .map_err(GenerationGatewayError::OutputNotDecodable),
                },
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
        let text_decoder = &mut self.text_decoder;

        self.generation_receiver.output_tokens.recv().await.map(
            |OutputToken {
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
