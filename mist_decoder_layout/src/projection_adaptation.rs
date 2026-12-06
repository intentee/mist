use crate::low_rank_adaptation::LowRankAdaptation;
use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionAdaptation {
    LowRank(Box<LowRankAdaptation>),
    Unadapted,
}

impl MapTensorNames for ProjectionAdaptation {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::LowRank(low_rank) => low_rank.with_mapped_tensor_names(map).map(Self::LowRank),
            Self::Unadapted => Ok(Self::Unadapted),
        }
    }
}
