use std::fs;
use std::fs::Permissions;
use std::os::unix::fs::PermissionsExt;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;

#[test]
fn a_target_directory_in_an_unsearchable_directory_cannot_be_inspected() {
    let parent = TempDir::new().unwrap();
    let unsearchable = parent.path().join("unsearchable");
    let target_directory = unsearchable.join("target");

    fs::create_dir(&unsearchable).unwrap();
    fs::set_permissions(&unsearchable, Permissions::from_mode(0o000)).unwrap();

    let staged = StagedDirectory::with_copied_files_beside(&target_directory, &[]);

    fs::set_permissions(&unsearchable, Permissions::from_mode(0o700)).unwrap();

    assert!(matches!(
        staged,
        Err(StagedDirectoryError::TargetDirectoryNotInspectable { path, .. })
            if path == target_directory
    ));
}
