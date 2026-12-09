use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn archive_in_big_endian_byte_order_is_rejected() {
    let archive = WrittenTorchArchive::write_entries(&[UncompressedZipEntry::named(
        "head/byteorder",
        b"big",
    )])
    .unwrap();

    assert!(matches!(
        TorchCheckpoint::read(&archive.path, "head"),
        Err(TorchCheckpointError::ByteOrderUnsupported { byte_order }) if byte_order == b"big"
    ));
}
