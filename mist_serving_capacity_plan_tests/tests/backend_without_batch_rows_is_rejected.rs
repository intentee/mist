use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn backend_without_batch_rows_is_rejected() {
    let variant = Qwen3_5_0_8b::default();

    assert!(matches!(
        CapacityPlan::new(
            &variant,
            Rtx5090.memory_budget_bytes(),
            &BackendProfile {
                batch_row_capacity: 0,
                ..planning_backend_profile(&variant).unwrap()
            }
        ),
        Err(CapacityPlanError::BackendWithoutBatchRows {
            served_model_id: "qwen3.5-0.8b"
        })
    ));
}
