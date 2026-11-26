use std::path::PathBuf;

use tempfile::TempDir;

use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

use crate::torch_archive_fixture_error::TorchArchiveFixtureError;
use crate::uncompressed_zip_bytes::UncompressedZipBytes;
use crate::uncompressed_zip_entry::UncompressedZipEntry;

pub struct WrittenTorchArchive {
    pub directory: TempDir,
    pub path: PathBuf,
}

impl WrittenTorchArchive {
    /// # Errors
    ///
    /// Returns [`TorchArchiveFixtureError::ArchiveNotWritten`] when the temporary archive file cannot be written.
    pub fn write(bytes: &[u8]) -> Result<Self, TorchArchiveFixtureError> {
        WrittenTemporaryFile::write("head.pt", bytes)
            .map(|WrittenTemporaryFile { directory, path }| Self { directory, path })
            .map_err(TorchArchiveFixtureError::ArchiveNotWritten)
    }

    /// # Errors
    ///
    /// Returns the [`TorchArchiveFixtureError`] of entries that cannot be encoded or written.
    pub fn write_entries(
        entries: &[UncompressedZipEntry],
    ) -> Result<Self, TorchArchiveFixtureError> {
        UncompressedZipBytes::encode(entries)
            .and_then(|UncompressedZipBytes { bytes, .. }| Self::write(&bytes))
    }
}
