use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_decoder_layout::hybrid_stack_layout::HybridStackLayout;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[test]
fn nvfp4_projection_whose_input_is_not_whole_blocks_is_rejected() {
    let mut decoder_layout = tiny_nvfp4_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    if let DecoderStackLayout::Hybrid(HybridStackLayout { layers, .. }) = &mut decoder_layout.layers
        && let Some(DecoderLayerLayout {
            mlp: MlpLayout::Swiglu(mlp),
            ..
        }) = layers.first_mut()
    {
        mlp.gate.shape.input_width = ProjectionInputWidth::of_columns(NonZeroU32::new(40).unwrap());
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
        Err(CudaMemoryLayoutError::Nvfp4ProjectionInputNotWholeBlocks {
            module_name: "layers.0.mlp.gate_proj".to_owned(),
            input_width: 40,
            block_element_count: 16,
        })
    );
}
