use std::fs;
use std::io;
use std::path::PathBuf;

use tempfile::TempDir;

#[derive(Debug)]
pub struct WrittenTemporaryFile {
    pub directory: TempDir,
    pub path: PathBuf,
}

impl WrittenTemporaryFile {
    /// # Errors
    ///
    /// Returns the [`io::Error`] of a temporary directory or file that cannot be created.
    pub fn write(file_name: &str, bytes: &[u8]) -> Result<Self, io::Error> {
        TempDir::new().and_then(|directory| {
            let path = directory.path().join(file_name);

            fs::write(&path, bytes).map(|()| Self { directory, path })
        })
    }
}
