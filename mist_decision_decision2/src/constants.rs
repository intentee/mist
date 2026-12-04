use crate::decision2_head_tensor::Decision2HeadTensor;

/// The tensors of the decision head checkpoint Decision-2.0's authors publish, in the order the head reads them.
pub const DECISION2_HEAD_TENSORS: [Decision2HeadTensor; 10] = [
    Decision2HeadTensor::CandidateMlpBias,
    Decision2HeadTensor::CandidateMlpWeight,
    Decision2HeadTensor::CandidateNormBias,
    Decision2HeadTensor::CandidateNormWeight,
    Decision2HeadTensor::KeyWeight,
    Decision2HeadTensor::QueryWeight,
    Decision2HeadTensor::QueryMlpWeight,
    Decision2HeadTensor::QueryNormBias,
    Decision2HeadTensor::QueryNormWeight,
    Decision2HeadTensor::ScalarWeight,
];
