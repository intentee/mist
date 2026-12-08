use thiserror::Error;

use mist_checkpoint_file_paths::checkpoint_file_paths_error::CheckpointFilePathsError;
use mist_cuda_loaded_engine::loaded_cuda_engine_error::LoadedCudaEngineError;
use mist_decision_clef::clef_error::ClefError;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_kev::kev_error::KevError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum CudaDecisionServerError {
    #[error("the Clef decision codec cannot be read from the checkpoint")]
    ClefCodecNotReadable(#[source] ClefError),
    #[error("the Clef joint head shards do not hold exactly the tensors of its layout")]
    ClefHeadCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the Clef joint head's tensor widths do not fit in 64 bits")]
    ClefHeadSchemasNotDerivable,
    #[error("the Decision-2.0 decision codec cannot be read from the checkpoint")]
    Decision2CodecNotReadable(#[source] Decision2Error),
    #[error("the decision head checkpoint cannot be joined to the backbone checkpoint")]
    DecisionHeadNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("the model's architecture has no decoder layout and tensor schemas")]
    DecoderLayoutAndTensorSchemasNotDerivable,
    #[error("the engine cannot be loaded")]
    EngineNotLoaded(#[source] LoadedCudaEngineError),
    #[error("the loaded engine cannot be started")]
    EngineNotStarted(#[source] LoadedCudaEngineError),
    #[error("the Kev backbone shards do not hold exactly the tensors of its adapted layout")]
    KevBackboneCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the Kev backbone and its adapter cannot be laid out")]
    KevBackboneNotLaidOut(#[source] KevError),
    #[error("the Kev decision codec cannot be read from the checkpoint")]
    KevCodecNotReadable(#[source] KevError),
    #[error("the checkpoint does not hold one Kev decision head file")]
    KevDecisionHeadNotLocated(#[source] CheckpointFilePathsError),
    #[error("the LoRA adapter files do not hold exactly the tensors of the adapter layout")]
    LoraAdapterCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the LoRA adapter checkpoint cannot be joined to the backbone checkpoint")]
    LoraAdapterNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("the warm-up token the model declares is not one token of its vocabulary")]
    WarmupTokenNotInVocabulary(#[source] TokenizerError),
    #[error("the weight shards do not hold exactly the tensors of the model's architecture")]
    WeightsCheckpointNotValidated(#[source] SafetensorsCheckpointError),
}
