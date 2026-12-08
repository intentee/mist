use thiserror::Error;

use mist_model_architecture_qwen3::qwen3_architecture_error::Qwen3ArchitectureError;

use mist_reference_transformer::reference_transformer_error::ReferenceTransformerError;

#[derive(Debug, Error)]
pub enum Qwen3ReferenceModelError {
    #[error("the architecture's decoder layout and tensor schemas cannot be derived")]
    LayoutAndSchemasNotDerivable(#[source] Qwen3ArchitectureError),
    #[error("the reference transformer cannot be built from the checkpoint")]
    ReferenceTransformer(#[source] ReferenceTransformerError),
}
