use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout::projection_input_quantization::ProjectionInputQuantization;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_decoder_layout::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_decoder_layout::hybrid_stack_layout::HybridStackLayout;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[test]
fn projections_reading_one_input_in_different_formats_are_rejected() {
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
        mlp.up.weights = ProjectionWeights::Fp8E4m3PerOutputChannel(
            Fp8E4m3ProjectionWeights::of_module("layers.0.mlp.up_proj".to_owned()),
        );
    }

    assert!(matches!(
        CudaMemoryLayout::new(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            tiny_cache_capacity(),
            0
        ),
        Err(CudaMemoryLayoutError::SharedInputFormatsDiffer {
            projection_names,
            input_quantizations,
        }) if projection_names == ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"]
            && matches!(
                input_quantizations.as_slice(),
                [
                    ProjectionInputQuantization::Nvfp4 { .. },
                    ProjectionInputQuantization::Fp8E4m3
                ]
            )
    ));
}
