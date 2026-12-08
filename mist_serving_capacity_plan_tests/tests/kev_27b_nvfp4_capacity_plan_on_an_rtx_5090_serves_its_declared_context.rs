use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn kev_27b_nvfp4_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &Kev27bNvfp4::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Kev27bNvfp4::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 3_852,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 1_152,
            kv_pages_per_recurrent_state: 75,
            served_context_tokens: 73_728,
        }
    );
}
