use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn decision2_eos_0_8b_nvfp4_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &Decision2Eos0_8bNvfp4::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&Decision2Eos0_8bNvfp4::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 393_216,
            kv_page_count: 68_796,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_recurrent_state: 52,
            served_context_tokens: 16_384,
        }
    );
}
