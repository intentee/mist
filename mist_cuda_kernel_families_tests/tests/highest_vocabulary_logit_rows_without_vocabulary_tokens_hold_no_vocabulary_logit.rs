use std::num::NonZeroU32;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::highest_vocabulary_logit_case::HighestVocabularyLogitCase;

#[test]
fn highest_vocabulary_logit_rows_without_vocabulary_tokens_hold_no_vocabulary_logit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert_eq!(
        HighestVocabularyLogitCase {
            logit_rows: vec![vec![1.0, 3.0, 2.0]],
            logit_row_width: NonZeroU32::new(3).unwrap(),
            vocabulary_token_ids: AllowedTokenIdSet { bit_words: vec![0] },
        }
        .kernel_highest_logit_bit_patterns(&kernels)
        .unwrap(),
        [[2, 0, 0]]
    );
}
