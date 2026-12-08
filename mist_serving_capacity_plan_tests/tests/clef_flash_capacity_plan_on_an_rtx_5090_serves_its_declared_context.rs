use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn clef_flash_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &ClefFlash::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&ClefFlash::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 5_028,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_recurrent_state: 26,
            served_context_tokens: 16_384,
        }
    );
}
