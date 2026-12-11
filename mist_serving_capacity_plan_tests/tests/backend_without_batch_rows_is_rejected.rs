use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn backend_without_batch_rows_is_rejected() {
    assert!(matches!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes(),
            &BackendProfile {
                batch_row_capacity: 0,
                ..planning_backend_profile()
            }
        ),
        Err(CapacityPlanError::BackendWithoutBatchRows {
            served_model_id: SERVED_MODEL_ID
        })
    ));
}
