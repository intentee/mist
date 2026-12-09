use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn entry_name_that_is_not_utf8_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&[UncompressedZipEntry {
        name: vec![0xff],
        data: Vec::new(),
    }])
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::ZipEntryNameNotUtf8 { entry_index: 0, source }) if source.as_bytes() == [0xff]
    ));
}
