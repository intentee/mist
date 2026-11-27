use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[test]
fn clef_flash_cuda_plan_holds_the_most_batch_rows_beside_a_full_context_sequence() {
    let variant = ClefFlash::default();
    let decoder_layout = variant.architecture().checked_decoder_layout().unwrap();
    let hidden_state_readout =
        CudaHiddenStateReadout::Program(variant.head_layout().readout_program().unwrap());
    let planned_backend = PlannedCudaBackend::with_most_fitting_batch_rows(
        ReservedCudaBackend::reserve(
            CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap(),
            &decoder_layout,
            CudaLogitReadout::Disabled,
            &hidden_state_readout,
            Rtx5090.memory_budget_bytes(),
            variant.max_context_tokens(),
        )
        .unwrap(),
        &decoder_layout,
        CudaLogitReadout::Disabled,
        &hidden_state_readout,
        &variant,
        &Rtx5090,
    )
    .unwrap();

    assert_eq!(
        planned_backend.capacity_plan,
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 276,
            state_slot_count: 248,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_state_snapshot: 26,
        }
    );
}
