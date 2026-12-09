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

#[test]
fn shared_expert_shaped_unlike_the_experts_is_rejected() {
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
        mixture_of_experts.shared_expert.up.shape.output_width = NonZeroU32::new(64).unwrap();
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
        Err(CudaMemoryLayoutError::SharedExpertShapeDiffersFromExperts {
            projection_name: "layers.0.mlp.shared_expert.up_proj".to_owned(),
            input_width: 128,
            output_width: 64,
            expert_input_width: 128,
            expert_output_width: 128,
        })
    );
}
