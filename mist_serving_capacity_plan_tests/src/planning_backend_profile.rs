use std::num::NonZeroU64;

use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_model_memory_footprint::model_memory_footprint::ModelMemoryFootprint;
use mist_model_memory_footprint::model_memory_footprint_error::ModelMemoryFootprintError;
use mist_model_variant::model_variant::ModelVariant;

/// # Errors
///
/// Returns the [`ModelMemoryFootprintError`] of a variant whose architecture has no memory footprint.
pub fn planning_backend_profile(
    variant: &dyn ModelVariant,
) -> Result<BackendProfile, ModelMemoryFootprintError> {
    let tokens_per_kv_page = NonZeroU64::MIN.saturating_add(63);

    ModelMemoryFootprint::new(variant.architecture(), tokens_per_kv_page).map(
        |ModelMemoryFootprint {
             weight_bytes,
             bytes_per_kv_page,
             recurrent_state_bytes_per_sequence,
         }| BackendProfile {
            tokens_per_kv_page,
            max_kv_pages_per_sequence: variant
                .max_context_tokens()
                .div_ceil(tokens_per_kv_page.get()),
            step_token_budget: NonZeroU64::MIN.saturating_add(63),
            batch_row_capacity: 256,
            kv_pages_per_recurrent_state: recurrent_state_bytes_per_sequence
                .div_ceil(bytes_per_kv_page.get()),
            memory_footprint: BackendMemoryFootprint {
                weights_and_workspace_bytes: weight_bytes.saturating_add(1_073_741_824),
                graph_pool_bytes: 536_870_912,
                bytes_per_kv_page,
            },
        },
    )
}
