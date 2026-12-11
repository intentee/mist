use thiserror::Error;

use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;

#[derive(Debug, Error)]
pub enum MistCommandError {
    #[error("the model cannot be downloaded")]
    Download {
        #[source]
        source: HuggingFaceDownloadError,
    },
    #[error("unsupported model `{served_model_id}`; expected `{expected_model_id}`")]
    UnsupportedModel {
        served_model_id: String,
        expected_model_id: &'static str,
    },
}
