use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn persistent_id_that_is_not_a_float_storage_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
        PickleBytes::default()
            .opcode(0x80)
            .raw(&[2])
            .opcode(b'(')
            .bin_unicode("storage")
            .global("collections", "OrderedDict")
            .bin_unicode("0")
            .bin_unicode("cpu")
            .bin_int1(1)
            .opcode(b't')
            .opcode(b'Q')
            .bytes
            .unwrap(),
        Vec::new(),
    ))
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::PickleStackValueUnexpected {
            opcode: b'Q',
            offset: 57
        })
    ));
}
