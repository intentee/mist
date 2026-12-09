use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;

#[test]
fn an_existing_target_directory_is_rejected() {
    let target_directory = TempDir::new().unwrap();

    assert!(matches!(
        StagedDirectory::with_copied_files_beside(target_directory.path(), &[]),
        Err(StagedDirectoryError::TargetDirectoryExists { path })
            if path == target_directory.path()
    ));
}
