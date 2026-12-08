use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_decoder_and_contents;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_prefill_sequences::final_hidden_state_of_every_token;
use mist_backend_cuda_tests::tiny_prefill_sequences::no_readout;
use mist_backend_cuda_tests::tiny_prefill_sequences::tiny_prefill_sequences;
use mist_backend_cuda_tests::tiny_single_layer_backend::tiny_single_layer_backend;
use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn single_layers_advanced_in_turn_reproduce_the_final_hidden_states_of_serving() {
    let token_ids_of_sequences = vec![vec![3, 7, 1, 9, 4], vec![2, 5, 8]];
    let architecture = tiny_cuda_qwen3_5_architecture();
    let decoder_layout_and_tensor_schemas = architecture
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap();
    let contents = TinySyntheticShard::calibrated_to_unit_activation_absmax()
        .contents_of(&decoder_layout_and_tensor_schemas)
        .unwrap();
    let shard = WrittenShard::write(&contents).unwrap();
    let model_weights = CudaModelWeights {
        decoder_layout: decoder_layout_and_tensor_schemas.decoder_layout.clone(),
        checkpoint: ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &decoder_layout_and_tensor_schemas.tensor_schemas,
            &[shard.path],
        )
        .unwrap(),
    };
    let mut serving =
        tiny_cuda_backend_of_decoder_and_contents(&decoder_layout_and_tensor_schemas, &contents)
            .unwrap();
    let serving_sequences = tiny_prefill_sequences(
        &serving.profile(),
        token_ids_of_sequences.clone(),
        final_hidden_state_of_every_token,
    )
    .unwrap();
    let serving_hidden_states = step_vectors(&mut serving, serving_sequences).unwrap();
    let whole_model_bytes_per_kv_page = serving.profile().memory_footprint.bytes_per_kv_page;
    let mut kernels = serving.unload().unwrap();
    let row_byte_count = usize::try_from(architecture.hidden_size).unwrap() * 2;
    let embedding = contents
        .tensor_bytes(
            &Qwen3_5TensorName::EmbedTokens.checkpoint_name(&architecture.checkpoint_layout),
        )
        .unwrap();
    let activation_rows: Vec<u8> = token_ids_of_sequences
        .iter()
        .flatten()
        .flat_map(|&token_id| {
            embedding
                .chunks_exact(row_byte_count)
                .nth(usize::try_from(token_id).unwrap())
                .unwrap()
                .to_vec()
        })
        .collect();
    let activation_row_count = NonZeroU32::new(8).unwrap();
    let store = kernels
        .device()
        .allocate_memory(activation_rows.len())
        .unwrap();
    let last_layer_index = architecture.layer_layout.layer_count - 1;
    let mut single_layer_hidden_states = Vec::new();

    kernels
        .device()
        .copy_to_device(&store, 0, &activation_rows)
        .unwrap();
    for layer_index in 0..=last_layer_index {
        let mut backend = tiny_single_layer_backend(
            kernels,
            &model_weights,
            layer_index,
            activation_row_count,
            CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer {
                activation_store_and_kv_page_size: CudaActivationStoreAndKvPageSize {
                    activation_store: *store,
                    whole_model_bytes_per_kv_page,
                },
            },
        )
        .unwrap();
        let single_layer_sequences = tiny_prefill_sequences(
            &backend.profile(),
            vec![(0..5).collect(), (5..8).collect()],
            if layer_index == last_layer_index {
                final_hidden_state_of_every_token
            } else {
                no_readout
            },
        )
        .unwrap();

        single_layer_hidden_states = step_vectors(&mut backend, single_layer_sequences).unwrap();
        kernels = backend.unload().unwrap();
    }
    kernels.device().free_memory(store).unwrap();
    kernels.unload().unwrap();

    assert_eq!(single_layer_hidden_states, serving_hidden_states);
}
