use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn budget_whose_pages_cannot_hold_a_one_page_request_with_its_recurrent_state_is_rejected() {
    let planning_profile = planning_backend_profile();
    let BackendMemoryFootprint {
        graph_pool_bytes,
        bytes_per_kv_page,
        ..
    } = planning_profile.memory_footprint;

    assert!(matches!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes(),
            &BackendProfile {
                memory_footprint: BackendMemoryFootprint {
                    weights_and_workspace_bytes: Rtx5090.memory_budget_bytes()
                        - graph_pool_bytes
                        - planning_profile.kv_pages_per_recurrent_state * bytes_per_kv_page.get(),
                    ..planning_profile.memory_footprint
                },
                ..planning_profile
            }
        ),
        Err(
            CapacityPlanError::BudgetCannotHoldOnePageRequestWithRecurrentState {
                kv_page_count: 26,
                kv_pages_per_recurrent_state: 26,
                ..
            }
        )
    ));
}
