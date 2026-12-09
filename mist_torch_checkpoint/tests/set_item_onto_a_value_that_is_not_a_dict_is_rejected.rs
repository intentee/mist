use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn set_item_onto_a_value_that_is_not_a_dict_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
        PickleBytes::default()
            .opcode(0x80)
            .raw(&[2])
            .opcode(b']')
            .bin_int1(1)
            .bin_int1(2)
            .opcode(b's')
            .bytes
            .unwrap(),
        Vec::new(),
    ))
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::PickleStackValueUnexpected {
            opcode: b's',
            offset: 7
        })
    ));
}
