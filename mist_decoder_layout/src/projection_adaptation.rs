use crate::low_rank_adaptation::LowRankAdaptation;

#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionAdaptation {
    LowRank(Box<LowRankAdaptation>),
    Unadapted,
}
