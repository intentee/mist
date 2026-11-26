use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

pub struct ProvisionedCheckpoint {
    pub served_model_id: &'static str,
    pub file_paths: CheckpointFilePaths,
    pub tokenizer: ModelTokenizer,
}
