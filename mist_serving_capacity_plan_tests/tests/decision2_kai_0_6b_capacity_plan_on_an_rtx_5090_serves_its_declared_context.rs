use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn decision2_kai_0_6b_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &Decision2Kai0_6b::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Decision2Kai0_6b::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 7_340_032,
            kv_page_count: 3_671,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 128,
            kv_pages_per_recurrent_state: 0,
            served_context_tokens: 8_192,
        }
    );
}
