use std::fs;
use std::fs::Permissions;
use std::os::unix::fs::PermissionsExt;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;

#[test]
fn a_target_directory_in_a_read_only_directory_gets_no_staging_directory() {
    let parent = TempDir::new().unwrap();
    let read_only = parent.path().join("read_only");

    fs::create_dir(&read_only).unwrap();
    fs::set_permissions(&read_only, Permissions::from_mode(0o500)).unwrap();

    let staged = StagedDirectory::with_copied_files_beside(&read_only.join("target"), &[]);

    fs::set_permissions(&read_only, Permissions::from_mode(0o700)).unwrap();

    assert!(matches!(
        staged,
        Err(StagedDirectoryError::StagingDirectoryNotCreated { parent, .. })
            if parent == read_only
    ));
}
