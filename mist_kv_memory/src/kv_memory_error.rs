use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum KvMemoryError {
    #[error("the KV page size does not fit in memory-sized integers")]
    TokensPerKvPageExceedsUsize(#[source] TryFromIntError),
}
