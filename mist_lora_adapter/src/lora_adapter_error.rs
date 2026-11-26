use thiserror::Error;

#[derive(Debug, Error)]
pub enum LoraAdapterError {
    #[error("the adapter tensor {name} is missing")]
    AdapterTensorMissing { name: String },
    #[error("the adapter tensor {name} holds {actual} elements, not {expected}")]
    AdapterTensorSizeMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("the base tensor {name} that the adapter targets is missing")]
    BaseTensorMissing { name: String },
    #[error("the base tensor {name} holds {actual} elements, not {expected}")]
    BaseTensorSizeMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
}
