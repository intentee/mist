use std::io::ErrorKind;

use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn missing_archive_file_is_reported() {
    let archive = WrittenTorchArchive::write(b"").unwrap();

    let absent_path = archive.directory.path().join("absent.pt");

    assert!(matches!(
        TorchCheckpoint::read(&absent_path, "head"),
        Err(TorchCheckpointError::ArchiveNotReadable { path, source })
            if path == absent_path && source.kind() == ErrorKind::NotFound
    ));
}
