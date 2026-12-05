use mist_cuda_memory_layout::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use mist_cuda_memory_layout::cuda_gated_attention_input_projections::CudaGatedAttentionInputProjections;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use mist_cuda_memory_layout::cuda_layer_regions::CudaLayerRegions;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::projection_input_quantization::ProjectionInputQuantization;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_fp8_qwen3_5_architecture::tiny_fp8_qwen3_5_architecture;

fn attention_projections_taking_fp8_e4m3_input(decoder_layout: &DecoderLayout) -> Vec<bool> {
    let layout = CudaMemoryLayout::new(
        decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    match layout.layers {
        CudaDecoderStackRegions::Hybrid(stack) => stack
            .layers
            .into_iter()
            .filter_map(|CudaLayerRegions { token_mixer, .. }| match token_mixer {
                CudaHybridTokenMixerRegions::GatedFullAttention {
                    input_projections, ..
                } => Some(match input_projections {
                    CudaGatedAttentionInputProjections::Bf16Fused { .. } => false,
                    CudaGatedAttentionInputProjections::Fp8E4m3Fused { .. } => true,
                    CudaGatedAttentionInputProjections::Separate(separate_input_projections) => {
                        separate_input_projections.projection_input_quantization
                            == ProjectionInputQuantization::Fp8E4m3
                    }
                }),
                CudaHybridTokenMixerRegions::GatedDeltaNet { .. } => None,
            })
            .collect(),
        CudaDecoderStackRegions::FullAttention(_) => Vec::new(),
    }
}

#[test]
fn fp8_e4m3_attention_projections_take_fp8_e4m3_input() {
    assert_eq!(
        [
            attention_projections_taking_fp8_e4m3_input(
                &tiny_fp8_qwen3_5_architecture()
                    .checked_decoder_layout_and_tensor_schemas()
                    .unwrap()
                    .decoder_layout
            ),
            attention_projections_taking_fp8_e4m3_input(&tiny_qwen3_5_decoder_layout().unwrap())
        ],
        [vec![true], vec![false]]
    );
}
