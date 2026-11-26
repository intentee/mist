use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn most_state_slots_beside_fixed_costs_above_the_device_budget_are_rejected() {
    let variant = Qwen3_5_0_8b::default();
    let planning_profile = planning_backend_profile(&variant, 256).unwrap();

    assert!(matches!(
        CapacityPlan::with_most_state_slots(
            &variant,
            &Rtx5090,
            &BackendProfile {
                memory_footprint: BackendMemoryFootprint {
                    weights_and_workspace_bytes: 30_000_000_000,
                    ..planning_profile.memory_footprint
                },
                ..planning_profile
            }
        ),
        Err(CapacityPlanError::FixedCostsExceedBudget {
            weights_and_workspace_bytes: 30_000_000_000,
            ..
        })
    ));
}
