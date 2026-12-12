use std::net::SocketAddr;

use mist_tokenizer::model_tokenizer::ModelTokenizer;

/// In-process served Qwen4 HTTP endpoint shared across served end-to-end trials.
pub struct ServedModel {
    pub model_id: &'static str,
    pub address: SocketAddr,
    pub model_tokenizer: ModelTokenizer,
}
