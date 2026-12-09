use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use mist_decision_kev_tests::written_kev_pointer_head::WrittenKevPointerHead;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

/// The layout of the head `tiny_kev_pointer_head_entries(2, 2)` writes: the record directory `head` that `UncompressedZipEntry::torch_checkpoint` names and the published Kev heads declare (`Kev0_8b`), hidden and pointer widths of 2, the chosen small shape of its `q` and `k` tensors, and its one extra entry `lora`, which the published Kev heads also ignore.
const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn readout_without_a_decision_point_is_rejected() {
    let head = WrittenKevPointerHead::write(&tiny_kev_pointer_head_entries(2, 2)).unwrap();

    assert!(matches!(
        KevPointerHead::read(&head.path, &LAYOUT)
            .unwrap()
            .option_scores(&DecisionRowReadoutVectors {
                vectors: Vec::new(),
            }),
        Err(KevError::DecisionPointVectorMissing {
            readout_vector_count: 0
        })
    ));
}
