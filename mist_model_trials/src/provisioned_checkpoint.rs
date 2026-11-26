use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

pub struct ProvisionedCheckpoint {
    pub served_model_id: &'static str,
    pub file_paths: CheckpointFilePaths,
    pub tokenizer_json: TokenizerJson,
    pub tokenizer: ModelTokenizer,
}
