use mist_backend_cuda::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;

use crate::purpose_round_launches::PurposeRoundLaunches;

pub struct CachedLayerBackend {
    pub canonically_named_layout: DecoderLayout,
    pub first_pass_purpose: CudaForwardPassPurpose,
    pub canonically_named_backend_state: ArenaBoundCudaBackendState,
    pub round_launches_of_purposes_other_than_backend_state: Vec<PurposeRoundLaunches>,
}
