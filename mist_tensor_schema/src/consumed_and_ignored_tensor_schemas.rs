use crate::tensor_schema::TensorSchema;

#[derive(Clone, Debug)]
pub struct ConsumedAndIgnoredTensorSchemas {
    pub consumed: TensorSchema,
    pub ignored: TensorSchema,
}
