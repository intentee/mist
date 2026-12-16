use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::mtp_qsa_layer_weights::MtpQsaLayerWeights;

#[derive(Clone, Copy, Debug)]
pub struct MtpLayerWeights {
    pub pre_fc_norm_embedding: CudaDeviceRegion,
    pub pre_fc_norm_hidden: CudaDeviceRegion,
    pub fc_embedding: CudaDeviceRegion,
    pub fc_hidden: CudaDeviceRegion,
    pub attn_hc: HyperConnectionWeights,
    pub qsa: MtpQsaLayerWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub moe: MoeLayerWeights,
    pub final_hc_mixer: HyperConnectionMixWeights,
}
