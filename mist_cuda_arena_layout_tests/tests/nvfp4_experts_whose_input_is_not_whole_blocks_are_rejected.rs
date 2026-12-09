use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;

#[test]
fn nvfp4_experts_whose_input_is_not_whole_blocks_are_rejected() {
    let mut decoder_layout = tiny_qwen3_5_moe_architecture()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    if let DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) = &mut decoder_layout.layers
        && let Some(DecoderLayerLayout {
            mlp: MlpLayout::MixtureOfExperts(mixture_of_experts),
            ..
        }) = layers.first_mut()
    {
        let input_width = ProjectionInputWidth::of_columns(NonZeroU32::new(40).unwrap());
        let shared_expert = &mut mixture_of_experts.shared_expert;

        mixture_of_experts.expert_widths.hidden = input_width;
        shared_expert.gate.shape.input_width = input_width;
        shared_expert.up.shape.input_width = input_width;
        shared_expert.down.shape.output_width = input_width.columns();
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
        Err(CudaMemoryLayoutError::Nvfp4ExpertInputNotWholeBlocks {
            input_width: 40,
            block_element_count: 16,
        })
    );
}
