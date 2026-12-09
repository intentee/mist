use std::fs;
use std::path::PathBuf;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory::StagedDirectory;
use mist_atomic_directory_creation::staged_file_copy::StagedFileCopy;

#[test]
fn a_staged_directory_renamed_to_its_target_holds_its_copied_and_written_files() {
    let parent = TempDir::new().unwrap();
    let source_head = parent.path().join("source_head.pt");
    let target_directory = parent.path().join("target");

    fs::write(&source_head, b"head").unwrap();

    let staged = StagedDirectory::with_copied_files_beside(
        &target_directory,
        &[StagedFileCopy {
            source_path: source_head,
            path_in_directory: PathBuf::from("heads/head.pt"),
        }],
    )
    .unwrap();

    fs::write(staged.staging_path().join("model.safetensors"), b"weights").unwrap();
    staged.renamed_to_target_directory().unwrap();

    assert_eq!(
        [
            fs::read(target_directory.join("model.safetensors")).unwrap(),
            fs::read(target_directory.join("heads").join("head.pt")).unwrap(),
        ],
        [b"weights".to_vec(), b"head".to_vec()]
    );
}
