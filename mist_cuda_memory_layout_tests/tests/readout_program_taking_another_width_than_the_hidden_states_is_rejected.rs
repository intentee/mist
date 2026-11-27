use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_readout_program::tiny_readout_program;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;

#[test]
fn readout_program_taking_another_width_than_the_hidden_states_is_rejected() {
    let decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();
    let hidden_width = decoder_layout.embedding.width;
    let program_input_width = hidden_width.saturating_add(1);

    assert_eq!(
        CudaMemoryLayout::new(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_tokens_per_kv_page(),
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::Program(tiny_readout_program(program_input_width).unwrap()),
            tiny_cache_capacity(),
            0,
        ),
        Err(CudaMemoryLayoutError::ReadoutProgramInputWidthMismatch {
            program_input_width,
            hidden_width,
        })
    );
}
