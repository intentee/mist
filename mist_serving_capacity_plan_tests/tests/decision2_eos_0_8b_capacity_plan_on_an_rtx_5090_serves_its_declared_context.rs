use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn decision2_eos_0_8b_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &Decision2Eos0_8b::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Decision2Eos0_8b::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 33_619,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_recurrent_state: 26,
            served_context_tokens: 16_384,
        }
    );
}
