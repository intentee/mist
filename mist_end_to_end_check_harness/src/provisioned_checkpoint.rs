use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

pub struct ProvisionedCheckpoint {
    pub served_model_id: &'static str,
    pub file_paths: CheckpointFilePaths,
    pub tokenizer: OpenedTokenizer,
}
