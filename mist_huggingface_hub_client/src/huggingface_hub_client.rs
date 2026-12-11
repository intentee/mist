use hf_hub::HFClientBuilder;
use hf_hub::HFClientSync;
use hf_hub::HFError;
use hf_hub::HFRepositorySync;
use hf_hub::repository::RepoType;

use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::huggingface_cache_miss_policy::HuggingFaceCacheMissPolicy;
use crate::huggingface_hub_and_cache::HuggingFaceHubAndCache;
use crate::huggingface_hub_client_error::HuggingFaceHubClientError;
use crate::local_checkpoint_file::LocalCheckpointFile;
use crate::local_checkpoint_files::LocalCheckpointFiles;
use crate::pinned_checkpoint_file_reference::PinnedCheckpointFileReference;

#[derive(Clone, Debug)]
pub struct HuggingFaceHubClient {
    cache_miss_policy: HuggingFaceCacheMissPolicy,
    client: HFClientSync,
}

impl HuggingFaceHubClient {
    /// # Errors
    ///
    /// Returns [`HuggingFaceHubClientError::ClientInitializationFailed`] when the Hugging Face client cannot be built for the hub and cache.
    pub fn new(
        cache_miss_policy: HuggingFaceCacheMissPolicy,
        hub_and_cache: &HuggingFaceHubAndCache,
    ) -> Result<Self, HuggingFaceHubClientError> {
        match hub_and_cache {
            HuggingFaceHubAndCache::Environment => HFClientSync::new(),
            HuggingFaceHubAndCache::Declared {
                endpoint,
                cache_directory,
            } => HFClientBuilder::new()
                .endpoint(endpoint.clone())
                .cache_dir(cache_directory.clone())
                .build_sync(),
        }
        .map_err(HuggingFaceHubClientError::ClientInitializationFailed)
        .map(|client| Self {
            cache_miss_policy,
            client,
        })
    }

    /// # Errors
    ///
    /// Returns [`HuggingFaceHubClientError::FileNotCached`] when a pinned file is not cached and the policy forbids downloading it, or another [`HuggingFaceHubClientError`] naming the first pinned file the Hugging Face client cannot provide.
    pub fn retrieve_checkpoint_files(
        &self,
        repository_pin: &HuggingFaceRepositoryPin,
    ) -> Result<LocalCheckpointFiles, HuggingFaceHubClientError> {
        let HuggingFaceRepositoryPin {
            repository_kind,
            owner,
            repository_name,
            ..
        } = *repository_pin;

        match repository_kind {
            HuggingFaceRepositoryKind::Dataset => {
                self.retrieved(&self.client.dataset(owner, repository_name), repository_pin)
            }
            HuggingFaceRepositoryKind::Model => {
                self.retrieved(&self.client.model(owner, repository_name), repository_pin)
            }
        }
    }

    fn retrieved<TRepoType: RepoType>(
        &self,
        repository: &HFRepositorySync<TRepoType>,
        &HuggingFaceRepositoryPin {
            owner,
            repository_name,
            commit_sha,
            ref files,
            ..
        }: &HuggingFaceRepositoryPin,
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

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use tempfile::TempDir;

    use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
    use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
    use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
    use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

    use super::HuggingFaceHubClient;
    use crate::huggingface_cache_miss_policy::HuggingFaceCacheMissPolicy;
    use crate::huggingface_hub_and_cache::HuggingFaceHubAndCache;
    use crate::huggingface_hub_client_error::HuggingFaceHubClientError;

    #[test]
    fn retrieving_a_dataset_from_a_hub_nothing_listens_on_fails() {
        let address_nothing_listens_on = TcpListener::bind("127.0.0.1:0")
            .and_then(|listener| listener.local_addr())
            .unwrap();
        let empty_cache = TempDir::new().unwrap();

        assert!(matches!(
            HuggingFaceHubClient::new(
                HuggingFaceCacheMissPolicy::Download,
                &HuggingFaceHubAndCache::Declared {
                    endpoint: format!("http://{address_nothing_listens_on}"),
                    cache_directory: empty_cache.path().to_path_buf(),
                },
            )
            .unwrap()
            .retrieve_checkpoint_files(&HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Dataset,
                owner: "allenai",
                repository_name: "ai2_arc",
                commit_sha: "0000000000000000000000000000000000000000",
                files: vec![CheckpointFile {
                    path_in_checkpoint: "ARC-Challenge/test-00000-of-00001.parquet",
                    role: CheckpointFileRole::EvaluationRecords,
                }],
            }),
            Err(HuggingFaceHubClientError::FileRetrievalFailed { .. })
        ));
    }

    #[test]
    fn retrieving_from_a_hub_nothing_listens_on_fails() {
        let address_nothing_listens_on = TcpListener::bind("127.0.0.1:0")
            .and_then(|listener| listener.local_addr())
            .unwrap();
        let empty_cache = TempDir::new().unwrap();

        assert!(matches!(
            HuggingFaceHubClient::new(
                HuggingFaceCacheMissPolicy::Download,
                &HuggingFaceHubAndCache::Declared {
                    endpoint: format!("http://{address_nothing_listens_on}"),
                    cache_directory: empty_cache.path().to_path_buf(),
                },
            )
            .unwrap()
            .retrieve_checkpoint_files(&HuggingFaceRepositoryPin {
                repository_kind: HuggingFaceRepositoryKind::Model,
                owner: "Qwen",
                repository_name: "Qwen3.5-0.8B",
                commit_sha: "2fc06364715b967f1860aea9cf38778875588b17",
                files: vec![CheckpointFile {
                    path_in_checkpoint: "tokenizer.json",
                    role: CheckpointFileRole::Tokenizer,
                }],
            }),
            Err(HuggingFaceHubClientError::FileRetrievalFailed { .. })
        ));
    }
}
