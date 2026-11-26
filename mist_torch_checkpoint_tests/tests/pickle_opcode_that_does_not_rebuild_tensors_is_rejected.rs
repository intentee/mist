use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_tests::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_tests::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_tests::written_torch_archive::WrittenTorchArchive;

#[test]
fn pickle_opcode_that_does_not_rebuild_tensors_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
        PickleBytes::default()
            .opcode(0x80)
            .raw(&[2])
            .opcode(b'N')
            .bytes
            .unwrap(),
        Vec::new(),
    ))
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::PickleOpcodeUnsupported {
            opcode: b'N',
            offset: 2
        })
    ));
}
