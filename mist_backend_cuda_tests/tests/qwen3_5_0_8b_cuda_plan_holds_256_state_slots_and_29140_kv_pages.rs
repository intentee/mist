use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn qwen3_5_0_8b_cuda_plan_holds_256_state_slots_and_29140_kv_pages() {
    let variant = Qwen3_5_0_8b::default();
    let reserved_backend = ReservedCudaBackend::reserve(
        CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap(),
        &variant.architecture.checked_decoder_layout().unwrap(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        Rtx5090.memory_budget_bytes(),
        variant.max_context_tokens(),
    )
    .unwrap();

    assert_eq!(
        CapacityPlan::with_most_state_slots(&variant, &Rtx5090, &reserved_backend.profile).unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 29_140,
            state_slot_count: 256,
            max_kv_pages_per_sequence: 4096,
            kv_pages_per_state_snapshot: 26,
        }
    );
}
