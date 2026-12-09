use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;

#[test]
fn query_projection_that_disagrees_with_its_query_and_gate_heads_is_rejected() {
    let mut decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();

    if let DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) = &mut decoder_layout.layers
        && let Some(HybridTokenMixerLayout::GatedFullAttention(attention)) = layers
            .get_mut(3)
            .map(|DecoderLayerLayout { token_mixer, .. }| token_mixer)
    {
        attention.query_projection.shape.output_width = NonZeroU32::new(12).unwrap();
    }

    assert_eq!(
        CudaMemoryLayout::new(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            tiny_cache_capacity(),
            0
        ),
        Err(CudaMemoryLayoutError::QueryAndGateWidthMismatch {
            projection_name: "model.language_model.layers.3.self_attn.q_proj.weight".to_owned(),
            output_width: 12,
            query_and_gate_width: 16,
        })
    );
}
