use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_chat_output::chat_output_error::ChatOutputError;
use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_decision_clef::clef_error::ClefError;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_kev::kev_error::KevError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_token_constraint_compiler_with_json_object_format::token_constraint_compiler_with_json_object_format_error::TokenConstraintCompilerWithJsonObjectFormatError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_server::mist_server_error::MistServerError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CudaModelServerError {
    #[error("the backend cannot be closed after serving")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the server ended with a failure")]
    ServerEndedWithFailure(#[source] MistServerError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the CUDA backend's capacity cannot be planned in its reserved device memory")]
    BackendCapacityNotPlanned(#[source] CudaBackendError),
    #[error("the capacity plan cannot be serialized for the status API")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the CUDA backend cannot reserve its device memory")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error(
        "the step capacity of the CUDA backend cannot be derived from the model's declared context"
    )]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] CudaBackendError),
    #[error(
        "the capacity plan's KV page count is zero or exceeds the CUDA backend's 32-bit page indices"
    )]
    CacheCapacityNotDerived(#[source] CudaBackendError),
    #[error("a checkpoint file role the server reads is not held by exactly one file")]
    CheckpointRoleNotExactlyOneFile(#[source] CheckpointFilePathsError),
    #[error("the Clef joint head shards do not hold exactly the tensors of its layout")]
    ClefHeadCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the Clef joint head's tensor widths do not fit in 64 bits")]
    ClefHeadSchemasNotDerivable,
    #[error("the Clef decision codec cannot be read from the checkpoint")]
    ClefCodecNotReadable(#[source] ClefError),
    #[error("the Decision-2.0 decision codec cannot be read from the checkpoint")]
    Decision2CodecNotReadable(#[source] Decision2Error),
    #[error("the decision head checkpoint cannot be joined to the backbone checkpoint")]
    DecisionHeadNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("an end-of-generation token of the model is not one token of its vocabulary")]
    EndOfGenerationTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the inference engine cannot be built")]
    EngineNotBuildable(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the inference engine cannot be planned from the capacity plan")]
    EngineNotPlanned(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine stopped while warming up")]
    EngineStoppedWhileWarmingUp(
        #[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the engine cannot be started")]
    EngineNotStartable(#[source] EngineThreadError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the model's embedding rows do not fit usize")]
    EmbeddingRowsExceedUsize(#[source] TryFromIntError),
    #[error("the output format of JSON objects cannot be compiled")]
    JsonObjectFormatNotCompilable(
        #[source] TokenConstraintCompilerWithJsonObjectFormatError<LlguidanceTokenConstraintError>,
    ),
    #[error("the Kev backbone and its adapter cannot be laid out")]
    KevBackboneNotLaidOut(#[source] KevError),
    #[error("the Kev decision codec cannot be read from the checkpoint")]
    KevCodecNotReadable(#[source] KevError),
    #[error("the LoRA adapter files do not hold exactly the tensors of the adapter layout")]
    LoraAdapterCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the LoRA adapter checkpoint cannot be joined to the backbone checkpoint")]
    LoraAdapterNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("the model's architecture has no decoder layout and tensor schemas")]
    DecoderLayoutAndTensorSchemasNotDerivable,
    #[error("the grammar compiler cannot be created for the vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the token byte table cannot be read from the tokenizer")]
    TokenByteTableNotReadable(#[source] TokenByteTableError),
    #[error("the warm-up token the model declares is not one token of its vocabulary")]
    WarmupTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the weight shards do not hold exactly the tensors of the model's architecture")]
    WeightsCheckpointNotValidated(#[source] SafetensorsCheckpointError),
}
