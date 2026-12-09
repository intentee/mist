use std::io;
use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TorchArchiveFixtureError {
    #[error("the archive file cannot be written")]
    ArchiveNotWritten(#[source] io::Error),
    #[error("a pickle string is longer than its 32-bit length prefix")]
    PickleStringTooLong(#[source] TryFromIntError),
    #[error("a size or offset of the archive does not fit its zip field")]
    ZipFieldOverflow(#[source] TryFromIntError),
}
