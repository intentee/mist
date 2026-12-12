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
fn recurrent_state_pool_deducts_from_remaining_device_budget_and_rejects_overflow() {
    let planning_profile = planning_backend_profile();
    let bytes_per_slot = 786_432;
    let bytes_per_snapshot_slot = 393_216;
    let slot_count = 100;
    let snapshot_slot_count = 2;
    let dual_pool_plan = CapacityPlan::new(
        SERVED_MODEL_ID,
        MAX_CONTEXT_TOKENS,
        Rtx5090.memory_budget_bytes(),
        Rtx5090.host_pinned_memory_budget_bytes(),
        &BackendProfile {
            kv_pages_per_recurrent_state: 0,
            memory_footprint: BackendMemoryFootprint {
                bytes_per_recurrent_state_slot: bytes_per_slot,
                bytes_per_recurrent_state_snapshot_slot: bytes_per_snapshot_slot,
                recurrent_state_slot_count: slot_count,
                recurrent_state_snapshot_slot_count: snapshot_slot_count,
                ..planning_profile.memory_footprint
            },
            ..planning_profile
        },
    )
    .unwrap();

    assert_eq!(dual_pool_plan.kv_page_count, 37_580);
    assert_eq!(
        dual_pool_plan.bytes_per_recurrent_state_slot,
        bytes_per_slot
    );
    assert_eq!(dual_pool_plan.recurrent_state_slot_count, slot_count);

    assert!(matches!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes(),
            &BackendProfile {
                memory_footprint: BackendMemoryFootprint {
                    bytes_per_recurrent_state_slot: u64::MAX,
                    recurrent_state_slot_count: 2,
                    ..planning_profile.memory_footprint
                },
                ..planning_profile
            }
        ),
        Err(
            CapacityPlanError::RecurrentStatePoolExceedsRemainingBudget {
                served_model_id: SERVED_MODEL_ID,
                bytes_per_recurrent_state_slot: u64::MAX,
                recurrent_state_slot_count: 2,
                ..
            }
        )
    ));
}
