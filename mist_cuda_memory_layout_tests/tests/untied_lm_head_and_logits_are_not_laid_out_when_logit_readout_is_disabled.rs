use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_logit_regions::CudaLogitRegions;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn untied_lm_head_and_logits_are_not_laid_out_when_logit_readout_is_disabled() {
    let decoder_layout = Qwen3_5Architecture {
        lm_head: Qwen3_5LmHead::Untied,
        ..tiny_qwen3_5_architecture()
    }
    .checked_decoder_layout_and_tensor_schemas()
    .unwrap()
    .decoder_layout;
    let layout = CudaMemoryLayout::new(
        &decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    assert!(
        tensor_row_sources(&layout, "lm_head.weight").is_empty()
            && layout.logit_regions == CudaLogitRegions::NotLaidOut
    );
}
