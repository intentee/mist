use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_logit_regions::CudaLogitRegions;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_decoder_layout_fixtures::tiny_hybrid_decoder::tiny_hybrid_decoder;

#[test]
fn untied_lm_head_and_logits_are_not_laid_out_when_logit_readout_is_disabled() {
    let decoder_layout = SyntheticDecoderSpec {
        tied_lm_head: false,
        ..tiny_hybrid_decoder()
    }
    .decoder_layout_and_tensor_schemas()
    .unwrap()
    .decoder_layout;
    let layout = CudaMemoryLayout::new(
        &decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    assert!(
        tensor_row_sources(&layout, "lm_head.weight").is_empty()
            && layout.logit_regions == CudaLogitRegions::NotLaidOut
    );
}
