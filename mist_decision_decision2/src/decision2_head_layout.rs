use std::num::NonZeroU16;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[derive(Clone, Copy, Debug)]
pub struct Decision2HeadLayout {
    pub hidden_dimension: NonZeroU16,
    pub head_dimension: NonZeroU16,
    pub layer_norm_epsilon: f64,
    pub dtype: &'static dyn Dtype,
}

impl CheckpointTensorSchemas for Decision2HeadLayout {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        let hidden = u64::from(self.hidden_dimension.get());
        let head = u64::from(self.head_dimension.get());
        let entry = |name: &str, shape: Vec<u64>| {
            TensorSchemaEntry::new(name.to_owned(), shape, self.dtype)
        };

        Some(TensorSchema {
            entries: vec![
                entry("candidate_mlp.bias", vec![head]),
                entry("candidate_mlp.weight", vec![head, hidden]),
                entry("candidate_norm.bias", vec![hidden]),
                entry("candidate_norm.weight", vec![hidden]),
                entry("key.weight", vec![head, hidden]),
                entry("query.weight", vec![head, hidden]),
                entry("query_mlp.weight", vec![head, hidden]),
                entry("query_norm.bias", vec![hidden]),
                entry("query_norm.weight", vec![hidden]),
                entry("scalar.weight", vec![1, head]),
            ],
        })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
            entries: Vec::new(),
        })
    }
}
