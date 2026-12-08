use std::io;
use std::path::PathBuf;

use thiserror::Error;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;

#[derive(Debug, Error)]
pub enum CheckpointLocationError {
    #[error("{} is declared by the checkpoint but cannot be read in its directory", path.display())]
    CheckpointFileMetadataNotRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the checkpoint of the model cannot be read from the Hugging Face cache")]
    CheckpointNotReadFromHuggingFaceCache(#[source] HuggingFaceCacheLookupError),
    #[error("{} is declared by the checkpoint as a file but is not a file", path.display())]
    CheckpointPathNotAFile { path: PathBuf },
    #[error("two files of the checkpoint are declared at {path_in_checkpoint}")]
    PathInCheckpointDeclaredTwice { path_in_checkpoint: &'static str },
    #[error(
        "a quantized checkpoint is never looked for in the Hugging Face cache; pass the directory `mist quantize` writes as `--checkpoint-directory`"
    )]
    QuantizedCheckpointGivenHuggingFaceCacheLocation,
}
