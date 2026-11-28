use mist_dtype::dtype::Dtype;

use crate::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5RuntimeCacheDtypes {
    pub kv_cache: Qwen3_5KvCacheFormat,
    pub convolution_state: &'static dyn Dtype,
    pub delta_rule_state: &'static dyn Dtype,
}
