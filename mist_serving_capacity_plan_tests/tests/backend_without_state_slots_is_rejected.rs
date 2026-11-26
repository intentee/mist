use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn backend_without_state_slots_is_rejected() {
    assert!(matches!(
        CapacityPlan::with_most_state_slots(
            &Qwen3_5_0_8b::default(),
            &Rtx5090,
            &planning_backend_profile(&Qwen3_5_0_8b::default(), 0).unwrap()
        ),
        Err(CapacityPlanError::NoStateSlotBesideFullContextSequence {
            served_model_id: "qwen3.5-0.8b"
        })
    ));
}
