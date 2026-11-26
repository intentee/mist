use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn clef_flash_holds_one_full_context_sequence_beside_189_state_slots() {
    assert_eq!(
        CapacityPlan::new(
            &ClefFlash::default(),
            &Rtx5090,
            &planning_backend_profile(&ClefFlash::default(), 189).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 280,
            state_slot_count: 189,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_state_snapshot: 26,
        }
    );
}
