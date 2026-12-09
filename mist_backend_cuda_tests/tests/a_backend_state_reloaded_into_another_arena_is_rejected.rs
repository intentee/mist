use std::collections::BTreeSet;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_parts::CudaBackendParts;
use mist_backend_cuda::kernel_families_and_arena::KernelFamiliesAndArena;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_shard;
use mist_backend_cuda_tests::tiny_cuda_qwen3_architecture::tiny_cuda_qwen3_architecture;
use mist_backend_cuda_tests::tiny_decoder_layout_and_tensor_schemas::tiny_decoder_layout_and_tensor_schemas;
use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

#[test]
fn a_backend_state_reloaded_into_another_arena_is_rejected() {
    let architecture = tiny_cuda_qwen3_architecture();
    let decoder_layout_and_tensor_schemas =
        tiny_decoder_layout_and_tensor_schemas(&architecture).unwrap();
    let written_shard = WrittenShard::write(
        &TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents_of(&decoder_layout_and_tensor_schemas)
            .unwrap(),
    )
    .unwrap();
    let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
        &decoder_layout_and_tensor_schemas.tensor_schemas,
        std::slice::from_ref(&written_shard.path),
    )
    .unwrap();
    let CudaBackendParts {
        state,
        kernel_families_and_arena:
            KernelFamiliesAndArena {
                kernels,
                arena: laid_out_arena,
            },
    } = tiny_cuda_backend_of_shard(&architecture, &written_shard.path)
        .unwrap()
        .into_parts();
    let other_arena = kernels.device().allocate_memory(1).unwrap();
    let other_arena_device_pointer = other_arena.device_pointer;
    let laid_out_arena_device_pointer = laid_out_arena.device_pointer;

    kernels.device().free_memory(laid_out_arena).unwrap();

    assert!(matches!(
        CudaBackend::reloaded(
            CudaBackendParts {
                state,
                kernel_families_and_arena: KernelFamiliesAndArena {
                    kernels,
                    arena: other_arena,
                },
            },
            &checkpoint,
            &mut WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(
                BTreeSet::new(),
            ),
        ),
        Err(CudaBackendError::ArenaNotWhereBackendStateWasLaidOut {
            arena_device_pointer,
            backend_state_arena_device_pointer,
        }) if arena_device_pointer == other_arena_device_pointer
            && backend_state_arena_device_pointer == laid_out_arena_device_pointer
    ));
}
