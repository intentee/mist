use std::io;
use std::path::PathBuf;

use thiserror::Error;

use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

#[derive(Debug, Error)]
pub enum CheckpointFilePathsError {
    #[error("{path} is declared by the checkpoint but cannot be read in its directory")]
    CheckpointFileMetadataNotRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the checkpoint of the model cannot be read from the Hugging Face cache")]
    CheckpointNotReadFromHuggingFaceCache(#[source] HuggingFaceCacheLookupError),
    #[error("{path} is declared by the checkpoint as a file but is not a file")]
    CheckpointPathNotAFile { path: PathBuf },
    #[error("{path_in_checkpoint} is declared by two files of the checkpoint")]
    PathInCheckpointDeclaredTwice { path_in_checkpoint: &'static str },
    #[error(
        "a quantized checkpoint is never looked for in the Hugging Face cache; pass the directory `mist quantize` writes as `--checkpoint-directory`"
    )]
    QuantizedCheckpointGivenHuggingFaceCacheLocation,
    #[error("the checkpoint holds {file_count} files of role {role:?}, not exactly one")]
    RoleNotExactlyOneFile {
        role: CheckpointFileRole,
        file_count: usize,
    },
}
