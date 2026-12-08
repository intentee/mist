use std::fs;

use tempfile::TempDir;

use mist_staged_directory::staged_directory::StagedDirectory;
use mist_staged_directory::staged_directory_error::StagedDirectoryError;

#[test]
fn a_staged_directory_is_not_moved_over_a_directory_that_appeared_meanwhile() {
    let parent = TempDir::new().unwrap();
    let target_directory = parent.path().join("target");
    let staged = StagedDirectory::with_copied_files_beside(&target_directory, &[]).unwrap();

    fs::create_dir(&target_directory).unwrap();
    fs::write(target_directory.join("model.safetensors"), b"").unwrap();

    let moved = staged.moved_into_target_directory();

    assert!(
        matches!(
            &moved,
            Err(StagedDirectoryError::StagingDirectoryNotMoved {
                target_directory: target,
                ..
            }) if *target == target_directory
        ) && fs::read_dir(parent.path()).unwrap().count() == 1,
        "{moved:?}"
    );
}
