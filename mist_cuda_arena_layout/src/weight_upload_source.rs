use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::rms_norm_weight_form::RmsNormWeightForm;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::device_weight_format::DeviceWeightFormat;
use crate::row_range::RowRange;
use crate::tensor_row_ranges::TensorRowRanges;

#[derive(Clone, Debug, PartialEq)]
pub enum WeightUploadSource {
    ConcatenatedTensorRows {
        tensor_row_ranges: Vec<TensorRowRanges>,
        row_width: NonZeroU32,
        device_format: DeviceWeightFormat,
    },
    DeltaRuleDecayRates {
        a_log_tensor_name: String,
    },
    Nvfp4InputGlobalScales {
        projections_by_shared_input: Vec<Vec<Nvfp4ProjectionWeights>>,
    },
    Nvfp4AccumulatorScales {
        projections: Vec<Nvfp4ProjectionWeights>,
    },
    NormScales {
        tensor_name: String,
        weight_form: RmsNormWeightForm,
    },
    RotaryInverseFrequencies(RotaryPositionEmbeddingLayout),
    TensorRows {
        tensor_name: String,
        row_width: NonZeroU32,
        row_ranges: Vec<RowRange>,
        device_format: DeviceWeightFormat,
    },
    Zeros,
}

impl MapTensorNames for WeightUploadSource {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::ConcatenatedTensorRows {
                tensor_row_ranges,
                row_width,
                device_format,
            } => tensor_row_ranges
                .with_mapped_tensor_names(map)
                .map(|tensor_row_ranges| Self::ConcatenatedTensorRows {
                    tensor_row_ranges,
                    row_width,
                    device_format,
                }),
            Self::DeltaRuleDecayRates { a_log_tensor_name } => a_log_tensor_name
                .with_mapped_tensor_names(map)
                .map(|a_log_tensor_name| Self::DeltaRuleDecayRates { a_log_tensor_name }),
            Self::Nvfp4InputGlobalScales {
                projections_by_shared_input,
            } => projections_by_shared_input
                .with_mapped_tensor_names(map)
                .map(|projections_by_shared_input| Self::Nvfp4InputGlobalScales {
                    projections_by_shared_input,
                }),
            Self::Nvfp4AccumulatorScales { projections } => projections
                .with_mapped_tensor_names(map)
                .map(|projections| Self::Nvfp4AccumulatorScales { projections }),
            Self::NormScales {
                tensor_name,
                weight_form,
            } => tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self::NormScales {
                    tensor_name,
                    weight_form,
                }),
            source_without_tensor_names @ (Self::RotaryInverseFrequencies(_) | Self::Zeros) => {
                Ok(source_without_tensor_names)
            }
            Self::TensorRows {
                tensor_name,
                row_width,
                row_ranges,
                device_format,
            } => tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self::TensorRows {
                    tensor_name,
                    row_width,
                    row_ranges,
                    device_format,
                }),
        }
    }
}
