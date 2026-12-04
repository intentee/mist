use crate::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use crate::tensor_schema::TensorSchema;
use crate::tensor_schema_error::TensorSchemaError;

#[derive(Clone, Debug)]
pub struct ConsumedAndIgnoredTensorSchemas {
    pub consumed: TensorSchema,
    pub ignored: TensorSchema,
}

impl ConsumedAndIgnoredTensorSchemas {
    /// # Errors
    ///
    /// Returns the [`TensorSchemaError`] of a consumed or ignored schema whose sizes do not fit in 64 bits.
    pub fn of_checkpoint(
        checkpoint_tensor_schemas: &dyn CheckpointTensorSchemas,
    ) -> Result<Self, TensorSchemaError> {
        checkpoint_tensor_schemas
            .checked_consumed_tensor_schema()
            .ok_or(TensorSchemaError::ConsumedTensorSchemaArithmeticOverflow)
            .and_then(|consumed| {
                checkpoint_tensor_schemas
                    .checked_ignored_tensor_schema()
                    .ok_or(TensorSchemaError::IgnoredTensorSchemaArithmeticOverflow)
                    .map(|ignored| Self { consumed, ignored })
            })
    }
}

impl CheckpointTensorSchemas for ConsumedAndIgnoredTensorSchemas {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        Some(self.consumed.clone())
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(self.ignored.clone())
    }
}
