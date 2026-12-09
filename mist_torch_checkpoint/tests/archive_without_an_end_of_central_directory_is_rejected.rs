use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn archive_without_an_end_of_central_directory_is_rejected() {
    let archive = WrittenTorchArchive::write(b"not a zip archive at all").unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::ZipEndOfCentralDirectoryMissing)
    ));
}
