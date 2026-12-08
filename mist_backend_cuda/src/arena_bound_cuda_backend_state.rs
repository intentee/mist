use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend_profile::BackendProfile;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_step_plan::cuda_sequence_slots::CudaSequenceSlots;
use mist_cuda_step_plan::delta_rule_chunking::DeltaRuleChunking;
use mist_decoder_layout::map_tensor_names::MapTensorNames;

use crate::cuda_backend_step_capacity::CudaBackendStepCapacity;
use crate::cuda_readout_row_sizes::CudaReadoutRowSizes;
use crate::cuda_round_launches::CudaRoundLaunches;

#[derive(Clone, Debug)]
pub struct ArenaBoundCudaBackendState {
    pub(crate) arena_device_pointer: u64,
    pub(crate) memory: CudaMemoryLayout,
    pub(crate) cache_capacity: CudaCacheCapacity,
    pub(crate) profile: BackendProfile,
    pub(crate) readout_row_sizes: CudaReadoutRowSizes,
    pub(crate) sequence_slots: CudaSequenceSlots,
    pub(crate) step_capacity: CudaBackendStepCapacity,
    pub(crate) forward_pass_purpose: CudaForwardPassPurpose,
    pub(crate) round_launches: CudaRoundLaunches,
    pub(crate) vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    pub(crate) step_metadata_bytes: Vec<u8>,
    pub(crate) delta_rule_chunking: DeltaRuleChunking,
}

impl ArenaBoundCudaBackendState {
    #[must_use]
    pub const fn forward_pass_purpose(&self) -> CudaForwardPassPurpose {
        self.forward_pass_purpose
    }
}

impl MapTensorNames for ArenaBoundCudaBackendState {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        self.memory
            .with_mapped_tensor_names(map)
            .map(|memory| Self { memory, ..self })
    }
}
