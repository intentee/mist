use std::path::Path;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;

#[test]
fn a_target_directory_without_a_parent_is_rejected() {
    assert!(matches!(
        StagedDirectory::with_copied_files_beside(Path::new(""), &[]),
        Err(StagedDirectoryError::TargetDirectoryWithoutParent { path })
            if path.as_os_str().is_empty()
    ));
}
