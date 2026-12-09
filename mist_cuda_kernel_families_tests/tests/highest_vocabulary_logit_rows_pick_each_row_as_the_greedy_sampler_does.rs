use std::num::NonZeroU32;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::highest_vocabulary_logit_case::HighestVocabularyLogitCase;

#[test]
fn highest_vocabulary_logit_rows_pick_each_row_as_the_greedy_sampler_does() {
    let logit_row_width: u32 = 1500;
    let excluded_token_id: u32 = 700;
    let base_row = |row: u32, offset: f32| -> Vec<f32> {
        (0..logit_row_width)
            .map(|token_id| {
                f32::from(
                    u16::try_from(token_id.wrapping_add(row).wrapping_mul(7919) % 2003).unwrap(),
                ) / 100.0
                    - offset
            })
            .collect()
    };
    let assigned = |mut logits: Vec<f32>, token_id: u32, logit: f32| -> Vec<f32> {
        *logits.get_mut(usize::try_from(token_id).unwrap()).unwrap() = logit;

        logits
    };
    let case = HighestVocabularyLogitCase {
        logit_rows: vec![
            assigned(
                assigned(
                    assigned(base_row(0, 30.0), excluded_token_id, 2000.0),
                    100,
                    1000.0,
                ),
                50,
                1000.0,
            ),
            assigned(
                assigned(base_row(1, 30.0), 900, f32::NAN),
                400,
                f32::INFINITY,
            ),
            assigned(assigned(base_row(2, 100.0), 1300, 0.0), 1200, -0.0),
        ],
        logit_row_width: NonZeroU32::new(logit_row_width).unwrap(),
        vocabulary_token_ids: AllowedTokenIdSet {
            bit_words: (0..logit_row_width.div_ceil(u32::BITS))
                .map(|word_index| {
                    if word_index == excluded_token_id / u32::BITS {
                        !(1_u32 << (excluded_token_id % u32::BITS))
                    } else {
                        u32::MAX
                    }
                })
                .collect(),
        },
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert_eq!(
        case.kernel_highest_logit_bit_patterns(&kernels).unwrap(),
        case.sampler_highest_logit_bit_patterns().unwrap()
    );
}
