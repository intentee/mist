use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn tensor_past_the_end_of_its_storage_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
        PickleBytes::default()
            .opcode(0x80)
            .raw(&[2])
            .global("torch._utils", "_rebuild_tensor_v2")
            .opcode(b'(')
            .raw(
                &PickleBytes::default()
                    .opcode(b'(')
                    .bin_unicode("storage")
                    .global("torch", "FloatStorage")
                    .bin_unicode("0")
                    .bin_unicode("cpu")
                    .bin_int1(6)
                    .opcode(b't')
                    .opcode(b'Q')
                    .bytes
                    .unwrap(),
            )
            .bin_int1(1)
            .bin_int1(2)
            .bin_int1(3)
            .opcode(0x86)
            .bin_int1(3)
            .bin_int1(1)
            .opcode(0x86)
            .opcode(0x89)
            .global("collections", "OrderedDict")
            .opcode(b')')
            .opcode(b'R')
            .opcode(b't')
            .opcode(b'R')
            .opcode(b'.')
            .bytes
            .unwrap(),
        vec![UncompressedZipEntry::named(
            "head/data/0",
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]
                .map(f32::to_le_bytes)
                .concat(),
        )],
    ))
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::TensorOutsideStorage { key, shape, storage_offset: 1, storage_element_count: 6 }) if key == "0" && shape == [2, 3]
    ));
}
