use std::ffi::c_uint;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MixtureOfExpertsLimits {
    pub max_expert_count: c_uint,
    pub max_experts_per_token: c_uint,
}
