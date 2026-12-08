use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;

#[test]
fn decoder_without_full_attention_layers_is_rejected() {
    let tiny = tiny_cuda_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        layer_layout: Qwen3_5LayerLayout {
            layer_count: 3,
            ..tiny.layer_layout
        },
        ..tiny
    };

    assert!(matches!(
        ReservedCudaBackend::reserve(
            CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap(),
            &architecture
                .checked_decoder_layout_and_tensor_schemas()
                .unwrap()
                .decoder_layout,
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            Rtx5090.memory_budget_bytes(),
            &CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS).unwrap(),
            CudaForwardPassPurpose::Serving,
        ),
        Err(CudaBackendError::DeviceMemoryNotLaidOut(
            CudaMemoryLayoutError::DecoderWithoutFullAttentionLayers
        ))
    ));
}
