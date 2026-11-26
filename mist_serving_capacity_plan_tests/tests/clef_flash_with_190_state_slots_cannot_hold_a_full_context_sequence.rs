use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn clef_flash_with_190_state_slots_cannot_hold_a_full_context_sequence() {
    assert!(matches!(
        CapacityPlan::new(
            &ClefFlash::default(),
            &Rtx5090,
            &planning_backend_profile(&ClefFlash::default(), 190).unwrap()
        ),
        Err(CapacityPlanError::MaxContextSequenceDoesNotFit {
            kv_page_count: 255,
            max_kv_pages_per_sequence: 256,
            ..
        })
    ));
}
