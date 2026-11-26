use mist_backend::backend_profile::BackendProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn fixed_costs_above_the_device_budget_are_rejected() {
    let backend_profile = BackendProfile {
        workspace_bytes: 30_000_000_000,
        ..planning_backend_profile(256)
    };

    assert!(matches!(
        CapacityPlan::new(&Qwen3_5_0_8b::default(), &Rtx5090, &backend_profile),
        Err(CapacityPlanError::FixedCostsExceedBudget {
            weight_bytes: 1_504_791_232,
            ..
        })
    ));
}
