use axum::http::StatusCode;
use thiserror::Error;
use tokio::sync::oneshot::error::RecvError;

use mist_backend::backend::Backend;
use mist_incremental_text_decoder::incremental_text_decoder_error::IncrementalTextDecoderError;
use mist_inference_engine::generation_failure::GenerationFailure;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_output_validator_json_schema::json_schema_output_validator_error::JsonSchemaOutputValidatorError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler_error::TopKTopPSamplerError;

#[derive(Debug, Error)]
pub enum GenerationGatewayError<TBackend: Backend<Error: 'static>, TCompilerError, TConstraintError>
{
    #[error("the engine stopped before the generation had an outcome")]
    EngineStoppedDuringGeneration(#[source] RecvError),
    #[error("the engine stopped before it could take the request")]
    EngineStoppedBeforeSubmission(#[source] RecvError),
    #[error("the grammar rejected a generated token while replaying the output")]
    GeneratedTokenRejectedOnReplay(#[source] TConstraintError),
    #[error("the generation failed: {failure:?}")]
    GenerationFailed {
        failure: GenerationFailure<TConstraintError>,
    },
    #[error(
        "output generated under a JSON Schema is validated before it is returned, so it cannot be streamed"
    )]
    JsonSchemaOutputNotStreamable,
    #[error("the JSON Schema cannot be compiled into an output validator")]
    JsonSchemaValidatorNotCompilable(#[source] JsonSchemaOutputValidatorError),
    #[error("the output grammar cannot be compiled into a token constraint")]
    OutputGrammarNotCompilable(#[source] TCompilerError),
    #[error("the generated output cannot be decoded as text")]
    OutputNotDecodable(#[source] IncrementalTextDecoderError),
    #[error("the generated output violates its JSON Schema")]
    OutputViolatesJsonSchema(#[source] JsonSchemaOutputValidatorError),
    #[error("a prompt token id is outside the token byte table")]
    PromptTokenIdOutsideTokenByteTable(#[source] TokenByteTableError),
    #[error("the prompt token id {token_id} is logit padding without a token")]
    PromptTokenIdUnassigned { token_id: u32 },
    #[error("the sampling parameters define no distribution")]
    SamplingParametersRejected(#[source] TopKTopPSamplerError),
    #[error("the engine rejected the generation request")]
    SubmissionRejected(#[source] InferenceEngineError<TBackend::Error>),
}

impl<TBackend: Backend<Error: 'static>, TCompilerError, TConstraintError>
    GenerationGatewayError<TBackend, TCompilerError, TConstraintError>
{
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::EngineStoppedDuringGeneration(_) => "engine_stopped_during_generation",
            Self::EngineStoppedBeforeSubmission(_) => "engine_stopped_before_submission",
            Self::GeneratedTokenRejectedOnReplay(_) => "generated_token_rejected_on_replay",
            Self::GenerationFailed { .. } => "generation_failed",
            Self::JsonSchemaOutputNotStreamable => "json_schema_output_not_streamable",
            Self::JsonSchemaValidatorNotCompilable(_) => "json_schema_validator_not_compilable",
            Self::OutputGrammarNotCompilable(_) => "output_grammar_not_compilable",
            Self::OutputNotDecodable(_) => "output_not_decodable",
            Self::OutputViolatesJsonSchema(_) => "output_violates_json_schema",
            Self::PromptTokenIdOutsideTokenByteTable(_) => {
                "prompt_token_id_outside_token_byte_table"
            }
            Self::PromptTokenIdUnassigned { .. } => "prompt_token_id_unassigned",
            Self::SamplingParametersRejected(_) => "sampling_parameters_rejected",
            Self::SubmissionRejected(_) => "submission_rejected",
        }
    }

    #[must_use]
    pub const fn status_code(&self) -> StatusCode {
        match self {
            Self::SubmissionRejected(inference_engine_error)
                if inference_engine_error.is_over_capacity() =>
            {
                StatusCode::TOO_MANY_REQUESTS
            }
            Self::SubmissionRejected(_)
            | Self::JsonSchemaOutputNotStreamable
            | Self::JsonSchemaValidatorNotCompilable(_)
            | Self::OutputGrammarNotCompilable(_)
            | Self::PromptTokenIdOutsideTokenByteTable(_)
            | Self::PromptTokenIdUnassigned { .. }
            | Self::SamplingParametersRejected(_) => StatusCode::BAD_REQUEST,
            Self::OutputNotDecodable(_) | Self::OutputViolatesJsonSchema(_) => {
                StatusCode::UNPROCESSABLE_ENTITY
            }
            Self::EngineStoppedDuringGeneration(_) | Self::EngineStoppedBeforeSubmission(_) => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            Self::GeneratedTokenRejectedOnReplay(_) | Self::GenerationFailed { .. } => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use axum::http::StatusCode;
    use tokio::sync::oneshot;

    use mist_admission_controller::admission_controller_error::AdmissionControllerError;
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_inference_engine::inference_engine_error::InferenceEngineError;

    use super::GenerationGatewayError;

    #[test]
    fn generation_cut_short_when_the_engine_stops_is_unavailable() {
        let (outcome_sender, outcome) = oneshot::channel::<()>();

        drop(outcome_sender);

        let error =
            GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::EngineStoppedDuringGeneration(
                outcome.blocking_recv().unwrap_err(),
            );

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "engine_stopped_during_generation",
                StatusCode::SERVICE_UNAVAILABLE
            )
        );
    }

    #[test]
    fn generated_token_the_grammar_rejects_on_replay_is_a_server_error() {
        let error = GenerationGatewayError::<ReferenceBackend, Infallible, std::fmt::Error>::GeneratedTokenRejectedOnReplay(
            std::fmt::Error,
        );

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "generated_token_rejected_on_replay",
                StatusCode::INTERNAL_SERVER_ERROR
            )
        );
    }

    #[test]
    fn submission_rejected_by_a_full_queue_is_too_many_requests() {
        let error =
            GenerationGatewayError::<ReferenceBackend, Infallible, Infallible>::SubmissionRejected(
                InferenceEngineError::SubmissionRejected(
                    AdmissionControllerError::QueueOverCapacityStateSlots,
                ),
            );

        assert_eq!(
            (error.kind(), error.status_code()),
            ("submission_rejected", StatusCode::TOO_MANY_REQUESTS)
        );
    }
}
