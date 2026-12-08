use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_recurrent_state_fragment_map::CudaRecurrentStateFragmentMap;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[test]
fn full_attention_decoder_carries_no_recurrent_state_in_its_kv_pages() {
    let architecture = tiny_qwen3_architecture();
    let layout = CudaMemoryLayout::new(
        &architecture
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        1024,
    )
    .unwrap();

    assert_eq!(
        layout.recurrent_state_fragment_map,
        CudaRecurrentStateFragmentMap {
            placements: Vec::new(),
            fragment_count: 0,
            kv_pages_per_recurrent_state: 0,
        }
    );
}
