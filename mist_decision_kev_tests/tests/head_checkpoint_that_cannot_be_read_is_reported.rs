use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use mist_decision_kev_tests::written_kev_pointer_head::WrittenKevPointerHead;
use mist_torch_checkpoint::torch_checkpoint_error::TorchCheckpointError;

const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn head_checkpoint_that_cannot_be_read_is_reported() {
    let head = WrittenKevPointerHead::write(&tiny_kev_pointer_head_entries(2, 2)).unwrap();

    assert!(matches!(
        KevPointerHead::read(&head.directory.path().join("absent.pt"), &LAYOUT),
        Err(KevError::HeadCheckpointNotReadable(
            TorchCheckpointError::ArchiveNotReadable { .. }
        ))
    ));
}
