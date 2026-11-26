use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn memory_after_fixed_costs_and_state_slots_is_floored_to_whole_kv_pages() {
    assert_eq!(
        CapacityPlan::new(
            &Qwen3_5_0_8b::default(),
            &Rtx5090,
            &planning_backend_profile(&Qwen3_5_0_8b::default(), 256).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 27_691,
            state_slot_count: 256,
            max_kv_pages_per_sequence: 4_096,
            kv_pages_per_state_snapshot: 26,
        }
    );
}
