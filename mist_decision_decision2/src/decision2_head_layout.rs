use std::num::NonZeroU16;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::constants::DECISION2_HEAD_TENSORS;
use crate::decision2_head_tensor::Decision2HeadTensor;

#[derive(Clone, Copy, Debug)]
pub struct Decision2HeadLayout {
    pub hidden_dimension: NonZeroU16,
    pub head_dimension: NonZeroU16,
    pub layer_norm_epsilon: f64,
    pub dtype: &'static dyn Dtype,
}

impl Decision2HeadLayout {
    #[must_use]
    pub fn tensor_schemas(&self) -> ConsumedAndIgnoredTensorSchemas {
        ConsumedAndIgnoredTensorSchemas {
            consumed: TensorSchema {
                entries: DECISION2_HEAD_TENSORS
                    .into_iter()
                    .map(|tensor| {
                        TensorSchemaEntry::new(
                            tensor.checkpoint_name().to_owned(),
                            self.tensor_shape(tensor),
                            self.dtype,
                        )
                    })
                    .collect(),
            },
            ignored: TensorSchema {
                entries: Vec::new(),
            },
        }
    }

    fn tensor_shape(&self, tensor: Decision2HeadTensor) -> Vec<u64> {
        let hidden = u64::from(self.hidden_dimension.get());
        let head = u64::from(self.head_dimension.get());

        match tensor {
            Decision2HeadTensor::CandidateMlpBias => vec![head],
            Decision2HeadTensor::CandidateMlpWeight
            | Decision2HeadTensor::KeyWeight
            | Decision2HeadTensor::QueryWeight
            | Decision2HeadTensor::QueryMlpWeight => vec![head, hidden],
            Decision2HeadTensor::CandidateNormBias
            | Decision2HeadTensor::CandidateNormWeight
            | Decision2HeadTensor::QueryNormBias
            | Decision2HeadTensor::QueryNormWeight => vec![hidden],
            Decision2HeadTensor::ScalarWeight => vec![1, head],
        }
    }
}
