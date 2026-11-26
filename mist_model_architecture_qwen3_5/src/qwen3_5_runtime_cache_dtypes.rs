use mist_dtype::dtype::Dtype;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5RuntimeCacheDtypes {
    pub kv_cache: &'static dyn Dtype,
    pub convolution_state: &'static dyn Dtype,
    pub delta_rule_state: &'static dyn Dtype,
}
