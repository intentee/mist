use mist_huggingface_hub_client::huggingface_cache_miss_policy::HuggingFaceCacheMissPolicy;
use mist_huggingface_hub_client::huggingface_hub_and_cache::HuggingFaceHubAndCache;
use mist_huggingface_hub_client::huggingface_hub_client::HuggingFaceHubClient;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;

#[derive(Clone, Debug)]
pub struct HuggingFaceCacheLookup {
    client: HuggingFaceHubClient,
}

impl HuggingFaceCacheLookup {
    /// # Errors
    ///
    /// Returns [`HuggingFaceCacheLookupError::HubClientNotCreated`] when the Hugging Face client cannot be built from the environment.
    pub fn new() -> Result<Self, HuggingFaceCacheLookupError> {
        HuggingFaceHubClient::new(
            HuggingFaceCacheMissPolicy::Fail,
            &HuggingFaceHubAndCache::Environment,
        )
        .map_err(HuggingFaceCacheLookupError::HubClientNotCreated)
        .map(|client| Self { client })
    }

    /// # Errors
    ///
    /// Returns [`HuggingFaceCacheLookupError::CheckpointLookupFailed`] when a pinned file is not in the shared Hugging Face cache or cannot be read from it.
    pub fn find_cached_checkpoint_files(
        &self,
        repository_pin: &HuggingFaceRepositoryPin,
    ) -> Result<LocalCheckpointFiles, HuggingFaceCacheLookupError> {
        self.client
            .retrieve_checkpoint_files(repository_pin)
            .map_err(|source| HuggingFaceCacheLookupError::CheckpointLookupFailed { source })
    }
}

#[cfg(test)]
mod tests {
    use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
    use mist_huggingface_hub_client::huggingface_hub_client_error::HuggingFaceHubClientError;
    use mist_huggingface_hub_client::pinned_checkpoint_file_reference::PinnedCheckpointFileReference;
    use mist_single_file_huggingface_pin_fixture::qwen3_5_0_8b_pin_restricted_to_file::qwen3_5_0_8b_pin_restricted_to_file;

    use super::HuggingFaceCacheLookup;
    use crate::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;

    #[test]
    fn cached_pinned_file_resolves_to_the_downloaded_local_path() {
        let license = qwen3_5_0_8b_pin_restricted_to_file("LICENSE");
        let downloaded = HuggingFaceDownloader::new()
            .unwrap()
            .download_into_cache(&license)
            .unwrap();

        assert_eq!(
            HuggingFaceCacheLookup::new()
                .unwrap()
                .find_cached_checkpoint_files(&license)
                .unwrap(),
            downloaded
        );
    }

    #[test]
    fn uncached_pinned_file_lookup_fails_as_not_cached() {
        assert!(matches!(
            HuggingFaceCacheLookup::new()
                .unwrap()
                .find_cached_checkpoint_files(&qwen3_5_0_8b_pin_restricted_to_file(
                    "file-never-requested-from-the-hub"
                )),
            Err(HuggingFaceCacheLookupError::CheckpointLookupFailed {
                source: HuggingFaceHubClientError::FileNotCached {
                    file: PinnedCheckpointFileReference {
                        path_in_repository: "file-never-requested-from-the-hub",
                        ..
                    }
                }
            })
        ));
    }
}
