use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_torch_checkpoint_fixtures::pickle_bytes::PickleBytes;
use mist_torch_checkpoint_fixtures::uncompressed_zip_entry::UncompressedZipEntry;
use mist_torch_checkpoint_fixtures::written_torch_archive::WrittenTorchArchive;

#[test]
fn head_checkpoint_root_that_is_not_a_dict_is_rejected() {
    let head = WrittenTorchArchive::write_entries(&UncompressedZipEntry::torch_checkpoint(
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

    assert!(matches!(
        KevPointerHead::read(
            &head.path,
            &KevPointerHeadLayout {
                record_directory: "head",
                hidden_dimension: NonZeroUsize::MIN,
                pointer_dimension: NonZeroU16::MIN,
                ignored_entry_keys: &[],
            }
        ),
        Err(KevError::HeadCheckpointRootNotADict)
    ));
}
