#[derive(Clone, Copy, Debug)]
pub enum Decision2HeadTensor {
    CandidateMlpBias,
    CandidateMlpWeight,
    CandidateNormBias,
    CandidateNormWeight,
    KeyWeight,
    QueryWeight,
    QueryMlpWeight,
    QueryNormBias,
    QueryNormWeight,
    ScalarWeight,
}

impl Decision2HeadTensor {
    #[must_use]
    pub const fn checkpoint_name(self) -> &'static str {
        match self {
            Self::CandidateMlpBias => "candidate_mlp.bias",
            Self::CandidateMlpWeight => "candidate_mlp.weight",
            Self::CandidateNormBias => "candidate_norm.bias",
            Self::CandidateNormWeight => "candidate_norm.weight",
            Self::KeyWeight => "key.weight",
            Self::QueryWeight => "query.weight",
            Self::QueryMlpWeight => "query_mlp.weight",
            Self::QueryNormBias => "query_norm.bias",
            Self::QueryNormWeight => "query_norm.weight",
            Self::ScalarWeight => "scalar.weight",
        }
    }
}
