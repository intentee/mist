use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn most_state_slots_of_clef_flash_are_the_189_beside_a_full_context_sequence() {
    assert_eq!(
        CapacityPlan::with_most_state_slots(
            &ClefFlash::default(),
            &Rtx5090,
            &planning_backend_profile(&ClefFlash::default(), 256).unwrap()
        )
        .unwrap(),
        CapacityPlan::new(
            &ClefFlash::default(),
            &Rtx5090,
            &planning_backend_profile(&ClefFlash::default(), 189).unwrap()
        )
        .unwrap()
    );
}
