use std::fs;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;

#[test]
fn a_staged_directory_is_removed_rather_than_renamed_over_an_empty_directory_that_appeared_meanwhile()
 {
    let parent = TempDir::new().unwrap();
    let target_directory = parent.path().join("target");
    let staged = StagedDirectory::with_copied_files_beside(&target_directory, &[]).unwrap();

    fs::write(staged.staging_path().join("model.safetensors"), b"weights").unwrap();
    fs::create_dir(&target_directory).unwrap();

    let renamed = staged.renamed_to_target_directory();

    assert!(
        matches!(
            &renamed,
            Err(StagedDirectoryError::StagingDirectoryNotRenamed {
                target_directory: target,
                ..
            }) if *target == target_directory
        ) && fs::read_dir(parent.path()).unwrap().count() == 1
            && fs::read_dir(&target_directory).unwrap().count() == 0,
        "{renamed:?}"
    );
}
