use crate::tensor_schema::TensorSchema;

pub trait CheckpointTensorSchemas: Sync {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema>;

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema>;
}
