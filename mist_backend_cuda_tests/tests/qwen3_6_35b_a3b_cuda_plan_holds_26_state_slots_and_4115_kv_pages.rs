use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn qwen3_6_35b_a3b_cuda_plan_holds_26_state_slots_and_4115_kv_pages() {
    let variant = Qwen3_6_35bA3b::default();
    let decoder_layout = variant.architecture.checked_decoder_layout().unwrap();
    let planned_backend = PlannedCudaBackend::with_most_fitting_batch_rows(
        ReservedCudaBackend::reserve(
            CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap(),
            &decoder_layout,
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            Rtx5090.memory_budget_bytes(),
            variant.max_context_tokens(),
        )
        .unwrap(),
        &decoder_layout,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        &variant,
        &Rtx5090,
    )
    .unwrap();

    assert_eq!(
        planned_backend.capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 1_310_720,
            kv_page_count: 4_115,
            state_slot_count: 26,
            max_kv_pages_per_sequence: 4096,
            kv_pages_per_state_snapshot: 51,
        }
    );
}
