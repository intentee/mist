use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn decision2_kai_0_6b_cuda_plan_holds_256_batch_rows() {
    let variant = Decision2Kai0_6b::default();
    let decoder_layout = variant.architecture().checked_decoder_layout().unwrap();
    let planned_backend = PlannedCudaBackend::with_most_fitting_batch_rows(
        ReservedCudaBackend::reserve(
            CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap(),
            &decoder_layout,
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            Rtx5090.memory_budget_bytes(),
            variant.max_context_tokens(),
        )
        .unwrap(),
        &decoder_layout,
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        &variant,
        &Rtx5090,
    )
    .unwrap();

    assert_eq!(
        planned_backend.capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 7_340_032,
            kv_page_count: 3_875,
            state_slot_count: 256,
            max_kv_pages_per_sequence: 128,
            kv_pages_per_state_snapshot: 0,
        }
    );
}
