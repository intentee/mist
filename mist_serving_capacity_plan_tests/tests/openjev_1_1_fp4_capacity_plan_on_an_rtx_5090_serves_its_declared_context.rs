use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn openjev_1_1_fp4_capacity_plan_on_an_rtx_5090_serves_its_declared_context() {
    assert_eq!(
        CapacityPlan::new(
            &OpenJev1_1Fp4::default(),
            Rtx5090.memory_budget_bytes(),
            &planning_backend_profile(&OpenJev1_1Fp4::default()).unwrap()
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 4_194_304,
            kv_page_count: 1_320,
            batch_row_capacity: 256,
            max_kv_pages_per_sequence: 256,
            kv_pages_per_recurrent_state: 38,
            served_context_tokens: 16_384,
        }
    );
}
