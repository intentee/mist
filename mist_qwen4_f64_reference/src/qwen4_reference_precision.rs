/// Precision format of routed `MoE` experts and PLE n-gram shards in a Qwen4 reference checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4ReferencePrecision {
    Bf16,
    Nvfp4RoutedExperts,
}
