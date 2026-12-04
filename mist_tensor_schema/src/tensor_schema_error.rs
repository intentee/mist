use thiserror::Error;

#[derive(Debug, Error)]
pub enum TensorSchemaError {
    #[error("the sizes of the tensors the architecture consumes do not fit in 64 bits")]
    ConsumedTensorSchemaArithmeticOverflow,
    #[error("the sizes of the tensors the architecture ignores do not fit in 64 bits")]
    IgnoredTensorSchemaArithmeticOverflow,
}
