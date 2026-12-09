use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_paged_attention_kernels::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;

#[test]
fn derive_rotary_cosines_and_sines_rotated_pairs_past_the_block_limit_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.paged_attention().derive_rotary_cosines_and_sines(
            kernels.device(),
            DeriveRotaryCosinesAndSines {
                positions: *allocation,
                inverse_frequencies: *allocation,
                token_count: NonZeroU32::MIN,
                rotated_pair_count: NonZeroU32::new(1025).unwrap(),
                rotary_cosines: *allocation,
                rotary_sines: *allocation,
            }
        ),
        Err(
            PagedAttentionKernelsError::DeriveRotaryCosinesAndSinesRotatedPairsPastBlockLimit {
                rotated_pair_count: 1025,
                max_threads_per_block: 1024
            }
        )
    ));
}
