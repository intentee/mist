use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn declared_context_beyond_the_pages_is_served_as_the_longest_that_fits() {
    let variant = Qwen3_5_0_8b::default();
    let planning_profile = planning_backend_profile(&variant).unwrap();
    let BackendMemoryFootprint {
        graph_pool_bytes,
        bytes_per_kv_page,
        ..
    } = planning_profile.memory_footprint;
    let remaining_kv_page_count: u64 = 1_000;

    assert_eq!(
        CapacityPlan::new(
            &variant,
            Rtx5090.memory_budget_bytes(),
            &BackendProfile {
                memory_footprint: BackendMemoryFootprint {
                    weights_and_workspace_bytes: Rtx5090.memory_budget_bytes()
                        - graph_pool_bytes
                        - remaining_kv_page_count * bytes_per_kv_page.get(),
                    ..planning_profile.memory_footprint
                },
                ..planning_profile
            }
        )
        .unwrap(),
        CapacityPlan {
            bytes_per_kv_page: 786_432,
            kv_page_count: 1_000,
            batch_row_capacity: 256,
            kv_pages_per_recurrent_state: 26,
            max_kv_pages_per_sequence: 974,
            served_context_tokens: 62_336,
        }
    );
}
