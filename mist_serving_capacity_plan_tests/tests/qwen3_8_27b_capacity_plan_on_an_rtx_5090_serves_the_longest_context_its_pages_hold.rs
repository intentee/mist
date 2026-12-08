use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn qwen3_8_27b_capacity_plan_on_an_rtx_5090_serves_the_longest_context_its_pages_hold() {
    assert_eq!(
        CapacityPlan::new(
            &Qwen3_8_27b::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Qwen3_8_27b::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 2_097_152,
            kv_page_count: 2_640,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 2_565,
            kv_pages_per_recurrent_state: 75,
            served_context_tokens: 164_160,
        }
    );
}
