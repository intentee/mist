use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::attention_layout::AttentionLayout;

use crate::attention_widths::AttentionWidths;
use crate::cuda_kv_cache_element::CudaKvCacheElement;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaAttentionRegions {
    pub layout: AttentionLayout,
    pub widths: AttentionWidths,
    pub rotary_inverse_frequencies: CudaDeviceRegion,
    pub score_scale: f64,
    pub kv_cache_element: CudaKvCacheElement,
}
