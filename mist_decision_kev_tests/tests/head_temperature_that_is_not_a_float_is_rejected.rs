use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::kev_head_entry::KevHeadEntry;
use mist_decision_kev_tests::tiny_kev_head_entries::tiny_kev_head_entries;
use mist_decision_kev_tests::written_kev_head::WrittenKevHead;

const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn head_temperature_that_is_not_a_float_is_rejected() {
    let mut entries = tiny_kev_head_entries(2, 2);

    entries.retain(|entry| !matches!(entry, KevHeadEntry::Temperature(_)));
    entries.push(KevHeadEntry::IntValued { key: "temperature" });

    let head = WrittenKevHead::write(&entries).unwrap();

    assert!(matches!(
        KevPointerHead::read(&head.path, &LAYOUT),
        Err(KevError::HeadCheckpointEntryMalformed { key }) if key == "temperature"
    ));
}
