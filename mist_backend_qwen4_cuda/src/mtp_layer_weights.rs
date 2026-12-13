use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::qsa_layer_weights::QsaLayerWeights;

#[derive(Clone, Copy, Debug)]
pub struct MtpLayerWeights {
    pub pre_fc_norm_embedding: CudaDeviceRegion,
    pub pre_fc_norm_hidden: CudaDeviceRegion,
    pub fc_embedding: CudaDeviceRegion,
    pub fc_hidden: CudaDeviceRegion,
    pub attn_hc: HyperConnectionWeights,
    pub qsa: QsaLayerWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub moe: MoeLayerWeights,
    pub final_hc_mixer: HyperConnectionMixWeights,
}
