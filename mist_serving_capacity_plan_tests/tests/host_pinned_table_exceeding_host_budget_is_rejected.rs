use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn host_pinned_table_exceeding_host_budget_is_rejected() {
    let planning_profile = planning_backend_profile();
    let host_budget = Rtx5090.host_pinned_memory_budget_bytes();
    let required_host_bytes = host_budget.saturating_add(1);

    assert!(matches!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            host_budget,
            &BackendProfile {
                memory_footprint: BackendMemoryFootprint {
                    host_pinned_memory_bytes: required_host_bytes,
                    ..planning_profile.memory_footprint
                },
                ..planning_profile
            }
        ),
        Err(CapacityPlanError::HostPinnedMemoryExceedsBudget {
            served_model_id: SERVED_MODEL_ID,
            host_pinned_memory_budget_bytes,
            host_pinned_memory_bytes,
        }) if host_pinned_memory_budget_bytes == host_budget
            && host_pinned_memory_bytes == required_host_bytes
    ));
}
