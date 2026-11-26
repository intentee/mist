use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn most_state_slots_of_a_stateless_model_are_every_requested_slot() {
    assert_eq!(
        CapacityPlan::with_most_state_slots(
            &Decision2Kai0_6b::default(),
            &Rtx5090,
            &planning_backend_profile(&Decision2Kai0_6b::default(), 256).unwrap()
        )
        .unwrap()
        .state_slot_count,
        256
    );
}
