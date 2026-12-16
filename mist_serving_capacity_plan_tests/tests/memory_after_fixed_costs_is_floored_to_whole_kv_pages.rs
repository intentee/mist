use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;
use mist_serving_capacity_plan_tests::planning_backend_profile::planning_backend_profile;

#[test]
fn memory_after_fixed_costs_is_floored_to_whole_kv_pages() {
    let profile = planning_backend_profile();

    assert_eq!(
        CapacityPlan::new(
            SERVED_MODEL_ID,
            MAX_CONTEXT_TOKENS,
            Rtx5090.memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes(),
            &profile,
        )
        .unwrap(),
        CapacityPlan {
            device_memory_budget_bytes: Rtx5090.memory_budget_bytes(),
            host_pinned_memory_budget_bytes: Rtx5090.host_pinned_memory_budget_bytes(),
            weights_and_workspace_bytes: profile.memory_footprint.weights_and_workspace_bytes,
            bytes_per_kv_page: 786_432,
            kv_page_count: 37_681,
            bytes_per_recurrent_state_slot: 0,
            recurrent_state_slot_count: 0,
            recurrent_state_snapshot_slot_count: 0,
            active_slots: 256,
            step_token_budget: profile.step_token_budget.get(),
            batch_row_capacity: 256,
            kv_pages_per_recurrent_state: 26,
            max_kv_pages_per_sequence: 4_096,
            served_context_tokens: 262_144,
            predicted_decode_millitokens_per_second_per_slot: 0,
            guaranteed_unshared_tokens_per_slot: ((37_681 - 256 * 26) / 256)
                * profile.tokens_per_kv_page.get(),
            max_prompt_tokens: 262_144 - profile.tokens_per_kv_page.get(),
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::None,
            mtp_draft_kv_window_tokens: 0,
            sla_warning: None,
        }
    );
}
