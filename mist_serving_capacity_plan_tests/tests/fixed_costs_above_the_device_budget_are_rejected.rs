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
fn fixed_costs_above_the_device_budget_are_rejected() {
    let planning_profile = planning_backend_profile();
    let backend_profile = BackendProfile {
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes: 30_000_000_000,
            ..planning_profile.memory_footprint
        },
        ..planning_profile
    };

    assert!(matches!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes(),
            &backend_profile
        ),
        Err(CapacityPlanError::FixedCostsExceedBudget {
            weights_and_workspace_bytes: 30_000_000_000,
            ..
        })
    ));
}
