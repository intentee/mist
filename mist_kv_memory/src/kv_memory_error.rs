use thiserror::Error;

use mist_prefix_cache::prefix_cache_error::PrefixCacheError;

#[derive(Debug, Error)]
pub enum KvMemoryError {
    #[error("the prefix cache cannot reclaim the evictable pages a reservation needs")]
    EvictablePagesNotReclaimed(#[source] PrefixCacheError),
    #[error("the prefix cache cannot cache a filled KV page")]
    FilledKvPageNotCached(#[source] PrefixCacheError),
    #[error("the prefix cache cannot release the pages a finished sequence referenced")]
    FinishedSequencePagesNotReleased(#[source] PrefixCacheError),
    #[error("the prefix cache cannot look up the longest resumable prefix of a prompt")]
    ResumablePrefixLookupFailed(#[source] PrefixCacheError),
    #[error("the prefix cache cannot release a resumable prefix the reservation does not take")]
    ResumablePrefixNotReleased(#[source] PrefixCacheError),
    #[error("the prefix cache cannot retain the resumable prefix of a prompt")]
    ResumablePrefixNotRetained(#[source] PrefixCacheError),
    #[error("the prefix cache cannot attach a state snapshot to a cached page")]
    StateSnapshotNotAttached(#[source] PrefixCacheError),
}
