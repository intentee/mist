use crate::cuda_low_rank_update::CudaLowRankUpdate;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaProjectionAdaptation<const PIECE_COUNT: usize> {
    LowRank(Box<CudaLowRankUpdate<PIECE_COUNT>>),
    Unadapted,
}
