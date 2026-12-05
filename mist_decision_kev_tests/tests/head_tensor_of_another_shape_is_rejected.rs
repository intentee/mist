use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::kev_pointer_head_entry::KevPointerHeadEntry;
use mist_decision_kev_tests::kev_pointer_head_tensor::KevPointerHeadTensor;
use mist_decision_kev_tests::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use mist_decision_kev_tests::written_kev_pointer_head::WrittenKevPointerHead;

/// The layout of the head `tiny_kev_pointer_head_entries(2, 2)` writes: the record directory `head` that `UncompressedZipEntry::torch_checkpoint` names and the published Kev heads declare (`Kev0_8b`), hidden and pointer widths of 2, the chosen small shape of its `q` and `k` tensors, and its one extra entry `lora`, which the published Kev heads also ignore.
const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn head_tensor_of_another_shape_is_rejected() {
    let mut entries = tiny_kev_pointer_head_entries(2, 2);

    if let Some(KevPointerHeadEntry::Head { tensors }) = entries.first_mut() {
        tensors
            .retain(|tensor| !matches!(tensor, KevPointerHeadTensor::Float { name: "q.bias", .. }));
        tensors.push(KevPointerHeadTensor::Float {
            name: "q.bias",
            shape: vec![3],
            values: vec![0.0; 3],
        });
    }

    let head = WrittenKevPointerHead::write(&entries).unwrap();

    assert!(matches!(
        KevPointerHead::read(&head.path, &LAYOUT),
        Err(KevError::HeadTensorShapeMismatch { name, expected, actual }) if name == "q.bias" && expected == [2] && actual == [3]
    ));
}
