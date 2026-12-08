use std::num::NonZeroU32;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaGptqSolverCapacity {
    pub hessian_columns: NonZeroU32,
    pub tensor_weight_count: NonZeroUsize,
    pub tensor_group_scale_count: NonZeroUsize,
}
