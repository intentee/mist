use std::num::TryFromIntError;

use thiserror::Error;

use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;

use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum Qwen3_5ReferenceModelError {
    #[error("the backbone checkpoint does not validate against the architecture")]
    BackboneCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the LoRA adapter checkpoint does not validate against its tensor schemas")]
    LoraAdapterCheckpointNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the LoRA adapter checkpoint cannot be joined to the backbone checkpoint")]
    LoraAdapterNotJoinedToBackbone(#[source] SafetensorsCheckpointError),
    #[error("a dimension of the architecture does not fit in memory")]
    DimensionExceedsUsize(#[source] TryFromIntError),
    #[error("the architecture's decoder layout and tensor schemas cannot be derived")]
    LayoutAndSchemasNotDerivable(#[source] Qwen3_5ArchitectureError),
    #[error("the reference transformer cannot be built from the checkpoint")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
    #[error("the synthetic shard contents cannot be generated")]
    SyntheticShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the tiny synthetic checkpoint cannot be written")]
    SyntheticShardNotWritten(#[source] WrittenShardError),
}
