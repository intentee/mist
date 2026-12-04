use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn linear_attention_single_layer_sizes_its_kv_pages_by_the_whole_model_and_reads_the_activation_store()
 {
    let decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();
    let activation_store = CudaDeviceRegion {
        device_pointer: 4096,
        byte_count: 4 * 8 * 2,
    };
    let whole_model_bytes_per_kv_page = NonZeroU64::new(1024).unwrap();
    let layout = CudaMemoryLayout::of_weights_and_workspace(
        &decoder_layout
            .single_layer(0, NonZeroU32::new(4).unwrap())
            .unwrap(),
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
            activation_store,
            whole_model_bytes_per_kv_page,
        }),
        1 << 20,
    )
    .unwrap()
    .place_kv_page_pool(tiny_cache_capacity())
    .unwrap();

    assert!(
        layout.kv_page_pool.bytes_per_kv_page == whole_model_bytes_per_kv_page
            && layout.embedding.rows == activation_store
            && layout
                .weight_uploads
                .iter()
                .all(|upload| match &upload.source {
                    WeightUploadSource::TensorRows { tensor_name, .. } => {
                        *tensor_name != decoder_layout.embedding.tensor_name
                    }
                    _ => true,
                })
    );
}
