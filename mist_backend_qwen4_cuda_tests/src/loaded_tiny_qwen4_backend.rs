use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend_qwen4_cuda::qwen4_backend_capacity::Qwen4BackendCapacity;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;

use crate::qwen4_cuda_backend_test_error::Qwen4CudaBackendTestError;
use crate::synthetic_qwen4_checkpoint::SyntheticQwen4Checkpoint;
use crate::tiny_qwen4_dimensions::tiny_qwen4_dimensions;

/// Loaded tiny Qwen4 backend paired with its temporary synthetic checkpoint and vocabulary set.
pub struct LoadedTinyQwen4Backend {
    pub synthetic: SyntheticQwen4Checkpoint,
    pub vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    pub backend: Qwen4CudaBackend,
}

impl LoadedTinyQwen4Backend {
    /// Loads a synthetic tiny Qwen4 backend on the visible CUDA device.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] when shard creation, device open, kernel load, or backend load fails.
    pub fn load(
        precision: Qwen4CheckpointPrecision,
        seed: u64,
    ) -> Result<Self, Qwen4CudaBackendTestError> {
        Self::load_with_capacity(precision, seed, Self::tiny_capacity())
    }

    /// Loads a synthetic tiny Qwen4 backend on the visible CUDA device with a custom capacity.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] when shard creation, device open, kernel load, or backend load fails.
    pub fn load_with_capacity(
        precision: Qwen4CheckpointPrecision,
        seed: u64,
        capacity: Qwen4BackendCapacity,
    ) -> Result<Self, Qwen4CudaBackendTestError> {
        let dims = tiny_qwen4_dimensions();
        let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, seed)?;
        let vocabulary_token_ids = Arc::new(AllowedTokenIdSet::every_token_id_below(
            dims.vocabulary_size,
        ));
        let backend = Qwen4CudaBackend::load(
            Self::open_kernels()?,
            &synthetic.checkpoint,
            dims,
            precision,
            capacity,
            Arc::clone(&vocabulary_token_ids),
        )
        .map_err(|source| Qwen4CudaBackendTestError::Backend(Box::new(source)))?;

        Ok(Self {
            synthetic,
            vocabulary_token_ids,
            backend,
        })
    }

    /// Unloads kernel families, closes the CUDA device, and verifies primary context release.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] when unloading, closing, or leak verification fails.
    pub fn close_kernels(kernels: KernelFamilies) -> Result<(), Qwen4CudaBackendTestError> {
        let device = kernels
            .unload()
            .map_err(Qwen4CudaBackendTestError::KernelFamilies)?;
        device
            .close()
            .map_err(Qwen4CudaBackendTestError::CudaDriver)?;
        CudaDevice::verify_only_visible_released().map_err(Qwen4CudaBackendTestError::CudaDriver)
    }

    /// Opens the single visible CUDA device and loads all compiled kernel families.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] when opening the device or loading kernels fails.
    pub fn open_kernels() -> Result<KernelFamilies, Qwen4CudaBackendTestError> {
        let device =
            CudaDevice::open_only_visible().map_err(Qwen4CudaBackendTestError::CudaDriver)?;
        KernelFamilies::load(device).map_err(Qwen4CudaBackendTestError::KernelFamilies)
    }

    /// Returns the standard tiny backend capacity used by synthetic Qwen4 tests.
    #[must_use]
    pub const fn tiny_capacity() -> Qwen4BackendCapacity {
        Qwen4BackendCapacity {
            max_tokens_per_step: NonZeroU32::MIN.saturating_add(31),
            max_sequences_per_step: NonZeroU32::MIN.saturating_add(3),
            recurrent_state_slot_count: NonZeroU32::MIN.saturating_add(3),
            recurrent_state_snapshot_slot_count: 0,
            kv_page_count: NonZeroU32::MIN.saturating_add(255),
            tokens_per_kv_page: NonZeroU32::MIN.saturating_add(15),
            max_kv_pages_per_sequence: NonZeroU32::MIN.saturating_add(3),
            logit_readout_row_capacity: NonZeroU32::MIN.saturating_add(31),
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::None,
            mtp_draft_kv_window_tokens: NonZeroU32::MIN.saturating_add(63),
        }
    }
}
