use thiserror::Error;

use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_cuda_loaded_engine::loaded_cuda_engine_error::LoadedCudaEngineError;
use mist_cuda_ready_engine::ready_cuda_engine_error::ReadyCudaEngineError;
use mist_decision_clef::clef_error::ClefError;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_kev::kev_error::KevError;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CudaDecisionServerError {
    #[error("the Clef decision codec cannot be read from the checkpoint")]
    ClefCodecNotReadable(#[source] ClefError),
    #[error("the Clef joint head shards cannot be validated against its layout")]
    ClefHeadCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the Clef joint head's tensor widths do not fit in 64 bits")]
    ClefHeadSchemasNotDerivable,
    #[error("the readout program of the declared Clef head layout is not valid")]
    ClefReadoutProgramNotValid(#[source] ClefError),
    #[error("the Decision-2.0 decision codec cannot be read from the checkpoint")]
    Decision2CodecNotReadable(#[source] Decision2Error),
    #[error("the decision head checkpoint cannot be joined to the backbone checkpoint")]
    DecisionHeadNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("a dimension of the model's architecture is zero or overflows its integer type")]
    DecoderLayoutAndTensorSchemasNotDerivable,
    #[error("the engine cannot be loaded")]
    EngineNotLoaded(#[source] LoadedCudaEngineError),
    #[error("the loaded engine cannot be started")]
    EngineNotStarted(#[source] ReadyCudaEngineError),
    #[error("the Kev backbone and its adapter cannot be laid out")]
    KevBackboneNotLaidOut(#[source] KevError),
    #[error("the Kev decision codec cannot be read from the checkpoint")]
    KevCodecNotReadable(#[source] KevError),
    #[error("the checkpoint does not hold exactly one Kev decision head file")]
    KevDecisionHeadNotLocated(#[source] CheckpointFilePathsError),
    #[error("the OpenJev decision codec cannot be built from the tokenizer")]
    OpenJevCodecNotBuilt(#[source] OpenJevError),
    #[error("the LoRA adapter shards cannot be validated against the adapter layout")]
    LoraAdapterCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the LoRA adapter checkpoint cannot be joined to the backbone checkpoint")]
    LoraAdapterNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("the LoRA backbone shards cannot be validated against its base architecture")]
    LoraBackboneCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the warm-up token the model declares is not one token of its vocabulary")]
    WarmupTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the weight shards cannot be validated against the model's architecture")]
    WeightsCheckpointNotValidated(#[source] SafetensorsCheckpointError),
}
