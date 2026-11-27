use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn cache_fragments_hold_the_architecture_bytes_per_kv_page_and_state_slot() {
    let architecture = tiny_qwen3_5_architecture();
    let layout = CudaMemoryLayout::new(
        &tiny_qwen3_5_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_tokens_per_kv_page(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        1024,
    )
    .unwrap();
    let byte_count = |fragments: Vec<CudaDeviceRegion>| -> u64 {
        fragments
            .iter()
            .map(|&CudaDeviceRegion { byte_count, .. }| u64::try_from(byte_count).unwrap())
            .sum()
    };
    let bytes_per_kv_page = architecture.checked_kv_cache_bytes_per_token().unwrap() * 64;
    let bytes_per_state_slot = architecture.checked_bytes_per_state_slot().unwrap();

    assert_eq!(
        [
            byte_count(layout.checked_kv_page_fragments(2).unwrap()),
            byte_count(layout.checked_state_slot_fragments(1).unwrap()),
            layout.bytes_per_kv_page,
            layout.bytes_per_state_slot,
            layout.end_device_pointer - 1024 - layout.weights_and_workspace_bytes,
        ],
        [
            bytes_per_kv_page,
            bytes_per_state_slot,
            bytes_per_kv_page,
            bytes_per_state_slot,
            bytes_per_kv_page * 3 + bytes_per_state_slot * 2,
        ]
    );
}
