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
fn query_key_value_projection_that_disagrees_with_its_heads_is_rejected() {
    let mut decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();

    if let DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) = &mut decoder_layout.layers
        && let Some(HybridTokenMixerLayout::GatedDeltaNet(delta_net)) = layers
            .first_mut()
            .map(|DecoderLayerLayout { token_mixer, .. }| token_mixer)
    {
        delta_net.query_key_value_projection.shape.output_width = NonZeroU32::new(15).unwrap();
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
        Err(CudaMemoryLayoutError::QueryKeyValueWidthMismatch {
            projection_name: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
                .to_owned(),
            output_width: 15,
            query_key_value_width: 16,
        })
    );
}
