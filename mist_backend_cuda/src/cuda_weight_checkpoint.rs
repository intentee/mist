use std::path::PathBuf;

use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;

pub struct CudaWeightCheckpoint<'weights> {
    pub tensor_schemas: &'weights dyn CheckpointTensorSchemas,
    pub shard_paths: Vec<PathBuf>,
}
