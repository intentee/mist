use mist_cuda_arena_layout::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use mist_cuda_arena_layout::cuda_delta_net_beta_and_decay_projections::CudaDeltaNetBetaAndDecayProjections;
use mist_cuda_arena_layout::cuda_delta_net_fp8_e4m3_input_projections::CudaDeltaNetFp8E4m3InputProjections;
use mist_cuda_arena_layout::cuda_delta_net_input_projections::CudaDeltaNetInputProjections;
use mist_cuda_arena_layout::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use mist_cuda_arena_layout::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use mist_cuda_arena_layout::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use mist_cuda_arena_layout::cuda_layer_regions::CudaLayerRegions;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_decoder_layout_fixtures::tiny_fp8_decoder::tiny_fp8_decoder;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[test]
fn delta_net_beta_and_decay_projections_upload_separately_when_fp8_e4m3() {
    let decoder_layout = SyntheticDecoderSpec {
        linear_beta_decay_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
        ..tiny_fp8_decoder()
    }
    .decoder_layout_and_tensor_schemas()
    .unwrap()
    .decoder_layout;
    let layout = CudaMemoryLayout::new(
        &decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    assert!(matches!(
        layout.layers,
        CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { ref layers, .. })
            if matches!(
                layers.first(),
                Some(CudaLayerRegions {
                    token_mixer: CudaHybridTokenMixerRegions::GatedDeltaNet {
                        weights: CudaDeltaNetWeightRegions {
                            input_projections: CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused(fused),
                            ..
                        },
                        ..
                    },
                    ..
                }) if matches!(
                    fused.as_ref(),
                    CudaDeltaNetFp8E4m3InputProjections {
                        beta_and_decay: CudaDeltaNetBetaAndDecayProjections::Separate { .. },
                        ..
                    }
                )
            )
    ));
}
