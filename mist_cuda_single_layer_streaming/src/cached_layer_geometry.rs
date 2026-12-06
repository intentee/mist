use mist_backend_cuda::cuda_backend_geometry::CudaBackendGeometry;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_decoder_layout::decoder_layout::DecoderLayout;

use crate::purpose_round_launches::PurposeRoundLaunches;

pub struct CachedLayerGeometry {
    pub canonically_named_layout: DecoderLayout,
    pub first_pass_purpose: CudaForwardPassPurpose,
    pub tensor_names_in_first_use_order: Vec<String>,
    pub backend_geometry: CudaBackendGeometry,
    pub round_launches_of_each_purpose: Vec<PurposeRoundLaunches>,
}
