use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn qwen3_6_35b_a3b_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &Qwen3_6_35bA3b::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Qwen3_6_35bA3b::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 1_310_720,
            kv_page_count: 4_585,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 4_096,
            kv_pages_per_recurrent_state: 51,
            served_context_tokens: 262_144,
        }
    );
}
