use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

pub struct ProvisionedCheckpoint {
    pub served_model_id: &'static str,
    pub file_paths: CheckpointFilePaths,
    pub tokenizer_document: TokenizerDocument,
    pub tokenizer: ModelTokenizer,
}
