use mist_huggingface_hub_client::huggingface_cache_miss_policy::HuggingFaceCacheMissPolicy;
use mist_huggingface_hub_client::huggingface_hub_and_cache::HuggingFaceHubAndCache;
use mist_huggingface_hub_client::huggingface_hub_client::HuggingFaceHubClient;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::huggingface_download_error::HuggingFaceDownloadError;

#[derive(Clone, Debug)]
pub struct HuggingFaceDownloader {
    client: HuggingFaceHubClient,
}

impl HuggingFaceDownloader {
    /// # Errors
    ///
    /// Returns [`HuggingFaceDownloadError::HubClientNotCreated`] when the Hugging Face client cannot be built from the environment.
    pub fn new() -> Result<Self, HuggingFaceDownloadError> {
        HuggingFaceHubClient::new(
            HuggingFaceCacheMissPolicy::Download,
            &HuggingFaceHubAndCache::Environment,
        )
        .map_err(HuggingFaceDownloadError::HubClientNotCreated)
        .map(|client| Self { client })
    }

    /// # Errors
    ///
    /// Returns [`HuggingFaceDownloadError::CheckpointDownloadFailed`] when a pinned file cannot be downloaded into the shared Hugging Face cache.
    pub fn download_into_cache(
        &self,
        repository_pin: &HuggingFaceRepositoryPin,
    ) -> Result<LocalCheckpointFiles, HuggingFaceDownloadError> {
        self.client
            .retrieve_checkpoint_files(repository_pin)
            .map_err(|source| HuggingFaceDownloadError::CheckpointDownloadFailed { source })
    }
}

#[cfg(test)]
mod tests {
    use mist_huggingface_hub_client::huggingface_hub_client_error::HuggingFaceHubClientError;
    use mist_huggingface_hub_client::pinned_checkpoint_file_reference::PinnedCheckpointFileReference;
    use mist_single_file_huggingface_pin_fixture::qwen3_5_0_8b_pin_restricted_to_file::qwen3_5_0_8b_pin_restricted_to_file;

    use super::HuggingFaceDownloader;
    use crate::huggingface_download_error::HuggingFaceDownloadError;

    #[test]
    fn downloading_a_pinned_file_missing_from_the_repository_fails() {
        assert!(matches!(
            HuggingFaceDownloader::new()
                .unwrap()
                .download_into_cache(&qwen3_5_0_8b_pin_restricted_to_file("absent-file")),
            Err(HuggingFaceDownloadError::CheckpointDownloadFailed {
                source: HuggingFaceHubClientError::FileRetrievalFailed {
                    file: PinnedCheckpointFileReference {
                        path_in_repository: "absent-file",
                        ..
                    },
                    ..
                }
            })
        ));
    }
}
