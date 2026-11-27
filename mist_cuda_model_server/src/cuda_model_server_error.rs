use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_chat_output::chat_output_error::ChatOutputError;
use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_decision_clef::clef_error::ClefError;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_kev::kev_error::KevError;
use mist_engine_driver::engine_driver_error::EngineDriverError;
use mist_generation_gateway::generation_gateway_error::GenerationGatewayError;
use mist_inference_engine::inference_engine_error::InferenceEngineError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_server::mist_server_error::MistServerError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_json::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum CudaModelServerError {
    #[error("the backend cannot be closed after serving")]
    BackendNotClosed(#[source] CudaBackendError),
    #[error("the server failed while serving")]
    ServingFailed(#[source] MistServerError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the device memory of the CUDA backend cannot be reserved")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error("the CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] CudaBackendError),
    #[error("the model does not fit the device")]
    CapacityPlanNotFitting(#[source] CapacityPlanError),
    #[error("a checkpoint file role the server reads is not held by exactly one file")]
    CheckpointRoleNotExactlyOneFile(#[source] CheckpointFilePathsError),
    #[error("the Clef joint head shards do not hold exactly the tensors of its layout")]
    ClefHeadCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the Clef decision codec cannot be read from the checkpoint")]
    ClefCodecNotReadable(#[source] ClefError),
    #[error("the Decision-2.0 decision codec cannot be read from the checkpoint")]
    Decision2CodecNotReadable(#[source] Decision2Error),
    #[error("an end-of-generation token of the model is not one token of its vocabulary")]
    EndOfGenerationTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the inference engine cannot be built")]
    EngineNotBuildable(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine stopped while warming up")]
    EngineStoppedWhileWarmingUp(
        #[source] EngineDriverError<CudaBackend, LlguidanceTokenConstraintError>,
    ),
    #[error("the engine cannot be started")]
    EngineNotStartable(#[source] EngineDriverError<CudaBackend, LlguidanceTokenConstraintError>),
    #[error("the model's embedding rows do not fit usize")]
    EmbeddingRowsExceedUsize(#[source] TryFromIntError),
    #[error("the generation gateway cannot be created")]
    GenerationGatewayNotCreatable(
        #[source]
        GenerationGatewayError<
            CudaBackend,
            LlguidanceTokenConstraintError,
            LlguidanceTokenConstraintError,
        >,
    ),
    #[error("the Kev backbone and its adapter cannot be laid out")]
    KevBackboneNotLaidOut(#[source] KevError),
    #[error("the Kev decision codec cannot be read from the checkpoint")]
    KevCodecNotReadable(#[source] KevError),
    #[error("the LoRA adapter files do not hold exactly the tensors of the adapter layout")]
    LoraAdapterCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the weights of the model cannot be described to the CUDA backend")]
    ModelWeightsNotDescribable(#[source] CudaBackendError),
    #[error("the grammar compiler cannot be created for the vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the model states no end-of-generation token")]
    NoEndOfGenerationToken,
    #[error("the token byte table cannot be read from the tokenizer")]
    TokenByteTableNotReadable(#[source] TokenByteTableError),
    #[error("the tokenizer file cannot be read")]
    TokenizerJsonNotReadable(#[source] TokenizerJsonError),
    #[error("the tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
    #[error("the vocabulary holds no token to warm the engine up with")]
    VocabularyHoldsNoToken,
    #[error("the weight shards do not hold exactly the tensors of the model's architecture")]
    WeightsCheckpointNotValidated(#[source] SafetensorsCheckpointError),
}
