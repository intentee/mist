use std::fs;
use std::path::PathBuf;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;
use mist_atomic_directory_creation::staged_file_copy::StagedFileCopy;

#[test]
fn a_source_file_missing_from_disk_leaves_no_staging_directory() {
    let parent = TempDir::new().unwrap();
    let missing_source = parent.path().join("missing.json");
    let staged = StagedDirectory::with_copied_files_beside(
        &parent.path().join("target"),
        &[StagedFileCopy {
            source_path: missing_source.clone(),
            path_in_directory: PathBuf::from("tokenizer.json"),
        }],
    );

    assert!(
        matches!(
            &staged,
            Err(StagedDirectoryError::FileNotCopied { source_path, .. })
                if *source_path == missing_source
        ) && fs::read_dir(parent.path()).unwrap().count() == 0,
        "{staged:?}"
    );
}
