use hf_hub::HFClientSync;
use hf_hub::HFError;
use hf_hub::HFRepositorySync;
use hf_hub::repository::RepoType;

use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;
use mist_huggingface_checkpoint_pin::huggingface_repository_kind::HuggingFaceRepositoryKind;

use crate::huggingface_cache_miss_policy::HuggingFaceCacheMissPolicy;
use crate::huggingface_hub_client_error::HuggingFaceHubClientError;
use crate::local_checkpoint_file::LocalCheckpointFile;
use crate::local_checkpoint_files::LocalCheckpointFiles;
use crate::pinned_checkpoint_file_reference::PinnedCheckpointFileReference;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HuggingFaceHubClient {
    pub cache_miss_policy: HuggingFaceCacheMissPolicy,
}

impl HuggingFaceHubClient {
    /// # Errors
    ///
    /// Returns [`HuggingFaceHubClientError::FileNotCached`] when a pinned file is not cached and the policy forbids downloading it, or another [`HuggingFaceHubClientError`] naming the first pinned file the Hugging Face client cannot provide.
    pub fn retrieve_checkpoint_files(
        self,
        checkpoint_pin: &HuggingFaceCheckpointPin,
    ) -> Result<LocalCheckpointFiles, HuggingFaceHubClientError> {
        HFClientSync::new()
            .map_err(HuggingFaceHubClientError::ClientInitializationFailed)
            .and_then(|client| {
                let HuggingFaceCheckpointPin {
                    repository_kind,
                    owner,
                    repository_name,
                    ..
                } = *checkpoint_pin;

                match repository_kind {
                    HuggingFaceRepositoryKind::Dataset => {
                        self.retrieved(&client.dataset(owner, repository_name), checkpoint_pin)
                    }
                    HuggingFaceRepositoryKind::Model => {
                        self.retrieved(&client.model(owner, repository_name), checkpoint_pin)
                    }
                }
            })
    }

    fn retrieved<TRepoType: RepoType>(
        self,
        repository: &HFRepositorySync<TRepoType>,
        &HuggingFaceCheckpointPin {
            owner,
            repository_name,
            commit_sha,
            ref files,
            ..
        }: &HuggingFaceCheckpointPin,
    ) -> Result<LocalCheckpointFiles, HuggingFaceHubClientError> {
        let local_files_only = self.cache_miss_policy == HuggingFaceCacheMissPolicy::Fail;

        files
            .iter()
            .map(|&checkpoint_file| {
                let CheckpointFile {
                    path_in_checkpoint, ..
                } = checkpoint_file;
                let file = PinnedCheckpointFileReference {
                    owner,
                    repository_name,
                    commit_sha,
                    path_in_repository: path_in_checkpoint,
                };

                repository
                    .download_file()
                    .filename(path_in_checkpoint)
                    .revision(commit_sha)
                    .local_files_only(local_files_only)
                    .send()
                    .map(|local_path| LocalCheckpointFile {
                        checkpoint_file,
                        local_path,
                    })
                    .map_err(|source| match source {
                        HFError::LocalEntryNotFound { .. } => {
                            HuggingFaceHubClientError::FileNotCached { file }
                        }
                        source => HuggingFaceHubClientError::FileRetrievalFailed {
                            file,
                            source: Box::new(source),
                        },
                    })
            })
            .collect::<Result<Vec<LocalCheckpointFile>, HuggingFaceHubClientError>>()
            .map(|files| LocalCheckpointFiles { files })
    }
}
