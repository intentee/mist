use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn activation_store_holding_other_than_the_embedding_rows_of_a_single_layer_is_rejected() {
    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &tiny_qwen3_5_decoder_layout()
                .unwrap()
                .single_layer(0, NonZeroU32::new(4).unwrap())
                .unwrap(),
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
                activation_store: CudaDeviceRegion {
                    device_pointer: 4096,
                    byte_count: 10,
                },
                whole_model_bytes_per_kv_page: NonZeroU64::new(1024).unwrap(),
            }),
            1 << 20,
        ),
        Err(CudaMemoryLayoutError::ActivationStoreByteCountMismatch {
            required_byte_count: 64,
            region_byte_count: 10,
        })
    );
}
