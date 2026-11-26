use std::num::NonZeroU32;

#[derive(Clone, Debug, PartialEq)]
pub struct LowRankAdaptation {
    pub down_tensor_name: String,
    pub up_tensor_name: String,
    pub rank: NonZeroU32,
    pub scale: f64,
}
