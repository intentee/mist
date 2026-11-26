use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineCheckpointFiles {
    pub weight_shard_paths: Vec<PathBuf>,
    pub tokenizer_path: PathBuf,
}
