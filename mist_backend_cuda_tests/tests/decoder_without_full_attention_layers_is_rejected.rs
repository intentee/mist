use std::num::NonZeroU32;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_hybrid_decoder::tiny_cuda_hybrid_decoder;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

#[test]
fn decoder_without_full_attention_layers_is_rejected() {
    let spec = SyntheticDecoderSpec {
        layer_count: NonZeroU32::new(3).unwrap(),
        ..tiny_cuda_hybrid_decoder()
    };

    assert!(matches!(
        ReservedCudaBackend::reserve(
            KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap(),
            &spec
                .decoder_layout_and_tensor_schemas()
                .unwrap()
                .decoder_layout,
            CudaLogitReadout::Enabled,
            Rtx5090.memory_budget_bytes(),
            &CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS).unwrap(),
        ),
        Err(CudaBackendError::DeviceMemoryNotLaidOut(
            CudaMemoryLayoutError::DecoderWithoutFullAttentionLayers
        ))
    ));
}
