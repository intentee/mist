use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn kv_pages_short_of_one_max_context_sequence_are_rejected() {
    assert!(matches!(
        CapacityPlan::new(
            &Qwen3_5_0_8b::default(),
            &Rtx5090,
            &planning_backend_profile(&Qwen3_5_0_8b::default(), 1_175).unwrap()
        ),
        Err(CapacityPlanError::MaxContextSequenceDoesNotFit {
            kv_page_count: 4_085,
            max_kv_pages_per_sequence: 4_096,
            ..
        })
    ));
}
