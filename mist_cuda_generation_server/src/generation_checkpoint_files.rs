use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationCheckpointFiles {
    pub weight_shard_paths: Vec<PathBuf>,
    pub tokenizer_path: PathBuf,
}
