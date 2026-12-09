use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::kev_pointer_head_entry::KevPointerHeadEntry;
use mist_decision_kev_tests::kev_pointer_head_tensor::KevPointerHeadTensor;
use mist_decision_kev_tests::written_kev_pointer_head::WrittenKevPointerHead;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

/// The layout of the head this test writes: the record directory `head` that `UncompressedZipEntry::torch_checkpoint` names and the published Kev heads declare (`Kev0_8b`), hidden and pointer widths of 2, the chosen small shape of its `q` and `k` tensors, and its one extra entry `lora`, which the published Kev heads also ignore.
const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn pointer_head_scores_options_by_their_key_against_the_decision_query() {
    let head = WrittenKevPointerHead::write(&[
        KevPointerHeadEntry::Head {
            tensors: vec![
                KevPointerHeadTensor::Float {
                    name: "q.weight",
                    shape: vec![2, 2],
                    values: vec![1.0, 0.0, 0.0, 1.0],
                },
                KevPointerHeadTensor::Float {
                    name: "q.bias",
                    shape: vec![2],
                    values: vec![0.0, 0.0],
                },
                KevPointerHeadTensor::Float {
                    name: "k.weight",
                    shape: vec![2, 2],
                    values: vec![2.0, 0.0, 0.0, 2.0],
                },
                KevPointerHeadTensor::Float {
                    name: "k.bias",
                    shape: vec![2],
                    values: vec![1.0, 1.0],
                },
            ],
        },
        KevPointerHeadEntry::Temperature(2.0),
        KevPointerHeadEntry::IntValued { key: "lora" },
    ])
    .unwrap();

    assert_eq!(
        KevPointerHead::read(&head.path, &LAYOUT)
            .unwrap()
            .option_scores(&DecisionRowReadoutVectors {
                vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 2.0]],
            })
            .unwrap(),
        [5.0, 7.0]
            .map(|key_query_product: f64| { key_query_product * 2.0_f64.sqrt().recip() / 2.0 })
    );
}
