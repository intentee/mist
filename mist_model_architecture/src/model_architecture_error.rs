use thiserror::Error;

use mist_model_architecture_qwen3::qwen3_architecture_error::Qwen3ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;

#[derive(Debug, Error)]
pub enum ModelArchitectureError {
    #[error("the Qwen3 architecture cannot be derived")]
    Qwen3(#[source] Qwen3ArchitectureError),
    #[error("the Qwen3.5 architecture cannot be derived")]
    Qwen3_5(#[source] Qwen3_5ArchitectureError),
}
