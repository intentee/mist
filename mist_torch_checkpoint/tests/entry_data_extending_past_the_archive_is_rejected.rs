use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_bytes::UncompressedZipBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn entry_data_extending_past_the_archive_is_rejected() {
    let uncompressed_zip_bytes =
        UncompressedZipBytes::encode(&UncompressedZipEntry::torch_checkpoint(
            PickleBytes::default()
                .opcode(0x80)
                .raw(&[2])
                .bin_int1(1)
                .opcode(b'.')
                .bytes
                .unwrap(),
            Vec::new(),
        ))
        .unwrap();
    let central_directory_offset = uncompressed_zip_bytes.central_directory_offset;
    let archive = WrittenTorchArchive::write(
        &uncompressed_zip_bytes
            .with_bytes_at(
                central_directory_offset.saturating_add(20),
                &[0, 0, 0, 1, 0, 0, 0, 1],
            )
            .bytes,
    )
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::ZipEntryDataOutsideFile { name }) if name == "head/byteorder"
    ));
}
