use thiserror::Error;

use mist_model_architecture::model_architecture_error::ModelArchitectureError;

use mist_chat_output::chat_output_error::ChatOutputError;
use mist_cuda_loaded_engine::loaded_cuda_engine_error::LoadedCudaEngineError;
use mist_cuda_ready_engine::ready_cuda_engine_error::ReadyCudaEngineError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_token_constraint_compiler_with_json_object_format::token_constraint_compiler_with_json_object_format_error::TokenConstraintCompilerWithJsonObjectFormatError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CudaGenerationServerError {
    #[error("the tokenizer lacks a marker that splits chat output")]
    ChatOutputMarkersNotInVocabulary(#[source] ChatOutputError),
    #[error("the model's decoder layout and tensor schemas cannot be derived")]
    DecoderLayoutAndTensorSchemasNotDerivable(#[source] ModelArchitectureError),
    #[error("an end-of-generation token of the model is not one token of its vocabulary")]
    EndOfGenerationTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the engine cannot be loaded")]
    EngineNotLoaded(#[source] LoadedCudaEngineError),
    #[error("the loaded engine cannot be started")]
    EngineNotStarted(#[source] ReadyCudaEngineError),
    #[error("the grammar compiler cannot be created for the vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the output format of JSON objects cannot be compiled")]
    JsonObjectFormatNotCompilable(
        #[source] TokenConstraintCompilerWithJsonObjectFormatError<LlguidanceTokenConstraintError>,
    ),
    #[error("the warm-up token the model declares is not one token of its vocabulary")]
    WarmupTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the weight shards cannot be validated against the model's architecture")]
    WeightsCheckpointNotValidated(#[source] SafetensorsCheckpointError),
}
