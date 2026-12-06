use mist_backend_cuda::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;

use crate::canonically_named_layout::CanonicallyNamedLayout;
use crate::purpose_round_launches::PurposeRoundLaunches;

pub struct CachedLayerBackend {
    pub canonically_named_layout: CanonicallyNamedLayout,
    pub first_pass_purpose: CudaForwardPassPurpose,
    pub backend_state: ArenaBoundCudaBackendState,
    pub round_launches_of_other_purposes: Vec<PurposeRoundLaunches>,
}
