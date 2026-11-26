use std::num::NonZeroU64;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_memory_footprint::model_memory_footprint::ModelMemoryFootprint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::tiny_cuda_backend_error::TinyCudaBackendError;

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a synthetic shard, device, kernels or backend that cannot be set up.
pub fn tiny_cuda_backend(
    architecture: &dyn ModelArchitecture,
    kv_page_count: u64,
    state_slot_count: u64,
) -> Result<CudaBackend, TinyCudaBackendError> {
    let tokens_per_kv_page = NonZeroU64::MIN.saturating_add(63);
    let max_kv_pages_per_sequence: u64 = 2;
    let ModelMemoryFootprint {
        bytes_per_kv_page,
        bytes_per_state_slot,
        ..
    } = ModelMemoryFootprint::new(architecture, tokens_per_kv_page)
        .map_err(TinyCudaBackendError::MemoryFootprintNotComputable)?;
    let shard = SyntheticSafetensorsShard { seed: 1 }
        .generate_contents(architecture)
        .map_err(TinyCudaBackendError::ShardNotGenerated)
        .and_then(|contents| {
            WrittenShard::write(&contents).map_err(TinyCudaBackendError::ShardNotWritten)
        })?;
    let kernels = CudaDevice::open(0)
        .map_err(TinyCudaBackendError::DeviceNotOpened)
        .and_then(|device| {
            CudaKernels::load(device).map_err(TinyCudaBackendError::KernelsNotLoaded)
        })?;

    let weights = CudaModelWeights::of_architecture(architecture, vec![shard.path])
        .map_err(TinyCudaBackendError::ModelWeightsNotDescribable)?;

    ReservedCudaBackend::reserve(
        kernels,
        &weights,
        Rtx5090.memory_budget_bytes(),
        max_kv_pages_per_sequence.saturating_mul(tokens_per_kv_page.get()),
    )
    .and_then(|reserved_backend| {
        CudaBackend::load(
            reserved_backend,
            &weights,
            &CapacityPlan {
                bytes_per_kv_page: bytes_per_kv_page.get(),
                kv_page_count,
                state_slot_count,
                max_kv_pages_per_sequence,
                kv_pages_per_state_snapshot: bytes_per_state_slot.div_ceil(bytes_per_kv_page.get()),
            },
        )
    })
    .map_err(TinyCudaBackendError::BackendNotLoaded)
}
