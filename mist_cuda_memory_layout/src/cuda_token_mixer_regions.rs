use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;

use crate::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use crate::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaTokenMixerRegions {
    FullAttention {
        layout: FullAttentionLayout,
        weights: CudaAttentionWeightRegions,
        cache: CudaKeyValueRegions,
    },
    GatedDeltaNet {
        layout: GatedDeltaNetLayout,
        weights: CudaDeltaNetWeightRegions,
        cache: CudaRecurrentStateRegions,
    },
    GatedFullAttention {
        layout: FullAttentionLayout,
        weights: CudaAttentionWeightRegions,
        gate: CudaDeviceRegion,
        cache: CudaKeyValueRegions,
    },
}
