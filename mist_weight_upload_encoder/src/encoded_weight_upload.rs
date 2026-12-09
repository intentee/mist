use std::collections::BTreeMap;
use std::num::NonZeroU32;

use mist_cuda_arena_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_arena_layout::row_range::RowRange;
use mist_cuda_arena_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::tensor_byte_range::TensorByteRange;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_tensor_names::Nvfp4ProjectionTensorNames;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::weight_upload_encoder_error::WeightUploadEncoderError;

fn located_tensor<'tensors>(
    tensor_name: &str,
    checkpoint: &'tensors ValidatedSafetensorsCheckpoint,
) -> Result<&'tensors LocatedTensor, WeightUploadEncoderError> {
    checkpoint
        .tensor(tensor_name)
        .map_err(WeightUploadEncoderError::WeightTensorMissing)
}

fn decoded_values(
    tensor_name: &str,
    dtype: &dyn Dtype,
    bytes: &[u8],
) -> Result<Vec<f32>, WeightUploadEncoderError> {
    let bytes_not_decodable = WeightUploadEncoderError::WeightBytesNotDecodable {
        tensor_name: tensor_name.to_owned(),
    };

    dtype.decode_to_f32(bytes).ok_or(bytes_not_decodable)
}

fn decoded_tensor_values(
    tensor_name: &str,
    checkpoint: &ValidatedSafetensorsCheckpoint,
) -> Result<Vec<f32>, WeightUploadEncoderError> {
    located_tensor(tensor_name, checkpoint).and_then(|located_tensor| {
        located_tensor
            .read_bytes()
            .map_err(WeightUploadEncoderError::WeightTensorNotReadable)
            .and_then(|bytes| {
                decoded_values(tensor_name, located_tensor.schema_entry.dtype, &bytes)
            })
    })
}

fn nvfp4_shared_input_global_scale(
    projections_sharing_the_input: &[Nvfp4ProjectionWeights],
    checkpoint: &ValidatedSafetensorsCheckpoint,
) -> Result<Nvfp4InputGlobalScale, WeightUploadEncoderError> {
    let tensor_names = projections_sharing_the_input
        .iter()
        .map(
            |Nvfp4ProjectionWeights {
                 tensor_names:
                     Nvfp4ProjectionTensorNames {
                         input_global_scale, ..
                     },
                 ..
             }| input_global_scale.clone(),
        )
        .collect::<Vec<String>>();

    tensor_names
        .iter()
        .map(|tensor_name| decoded_tensor_values(tensor_name, checkpoint))
        .collect::<Result<Vec<Vec<f32>>, WeightUploadEncoderError>>()
        .map(|values_per_tensor| values_per_tensor.concat())
        .and_then(|values| match values.as_slice() {
            [] => Err(WeightUploadEncoderError::Nvfp4InputGlobalScaleAbsent {
                tensor_names: tensor_names.clone(),
            }),
            [first, rest @ ..] if rest.iter().all(|value| value.to_bits() == first.to_bits()) => {
                Ok(Nvfp4InputGlobalScale::of_global_scale(*first))
            }
            _ => Err(WeightUploadEncoderError::Nvfp4InputGlobalScalesDiffer {
                tensor_names: tensor_names.clone(),
                values,
            }),
        })
        .and_then(|input_global_scale| {
            let Nvfp4InputGlobalScale {
                global_scale,
                reciprocal_global_scale,
            } = input_global_scale;

            if [global_scale, reciprocal_global_scale]
                .iter()
                .all(|scale| scale.is_finite() && *scale > 0.0)
            {
                Ok(input_global_scale)
            } else {
                Err(
                    WeightUploadEncoderError::Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite {
                        tensor_names: tensor_names.clone(),
                        input_global_scale,
                    },
                )
            }
        })
}

fn nvfp4_input_global_scale_bytes(
    projections_by_shared_input: &[Vec<Nvfp4ProjectionWeights>],
    checkpoint: &ValidatedSafetensorsCheckpoint,
    input_global_scale_by_its_tensor_name: &mut BTreeMap<String, Nvfp4InputGlobalScale>,
) -> Result<Vec<u8>, WeightUploadEncoderError> {
    projections_by_shared_input
        .iter()
        .map(|projections_sharing_the_input| {
            nvfp4_shared_input_global_scale(projections_sharing_the_input, checkpoint).map(
                |input_global_scale| {
                    input_global_scale_by_its_tensor_name.extend(
                        projections_sharing_the_input.iter().map(
                            |Nvfp4ProjectionWeights {
                                 tensor_names:
                                     Nvfp4ProjectionTensorNames {
                                         input_global_scale: input_global_scale_tensor_name,
                                         ..
                                     },
                                 ..
                             }| {
                                (input_global_scale_tensor_name.clone(), input_global_scale)
                            },
                        ),
                    );

                    let Nvfp4InputGlobalScale {
                        global_scale,
                        reciprocal_global_scale,
                    } = input_global_scale;

                    [global_scale, reciprocal_global_scale]
                },
            )
        })
        .collect::<Result<Vec<[f32; 2]>, WeightUploadEncoderError>>()
        .map(|encoded_scales| F32Dtype.encode_from_f32(&encoded_scales.concat()))
}

fn nvfp4_accumulator_scale_bytes(
    projections: &[Nvfp4ProjectionWeights],
    checkpoint: &ValidatedSafetensorsCheckpoint,
    input_global_scale_by_its_tensor_name: &BTreeMap<String, Nvfp4InputGlobalScale>,
) -> Result<Vec<u8>, WeightUploadEncoderError> {
    projections
        .iter()
        .map(
            |Nvfp4ProjectionWeights {
                 tensor_names:
                     Nvfp4ProjectionTensorNames {
                         weight_global_scale: weight_global_scale_tensor_name,
                         input_global_scale: input_global_scale_tensor_name,
                         ..
                     },
                 ..
             }| {
            let input_global_scale_tensor_name = input_global_scale_tensor_name.clone();
            let weight_global_scale_tensor_name = weight_global_scale_tensor_name.clone();

            decoded_tensor_values(&weight_global_scale_tensor_name, checkpoint).and_then(
                move |weight_global_scales| {
                    input_global_scale_by_its_tensor_name
                        .get(&input_global_scale_tensor_name)
                        .copied()
                        .ok_or(
                            WeightUploadEncoderError::Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale {
                                input_global_scale_tensor_name,
                                weight_global_scale_tensor_name,
                            },
                        )
                        .map(|input_global_scale| {
                            weight_global_scales
                                .iter()
                                .map(|&weight_global_scale| {
                                    input_global_scale.accumulator_scale_with_weight_global_scale(
                                        weight_global_scale,
                                    )
                                })
                                .collect::<Vec<f32>>()
                        })
                },
            )
        })
        .collect::<Result<Vec<Vec<f32>>, WeightUploadEncoderError>>()
        .map(|accumulator_scales| F32Dtype.encode_from_f32(&accumulator_scales.concat()))
}

fn selected_row_bytes(
    tensor_name: &str,
    located_tensor: &LocatedTensor,
    row_width: u32,
    row_ranges: &[RowRange],
) -> Result<Vec<u8>, WeightUploadEncoderError> {
    let row_byte_count = located_tensor
        .schema_entry
        .dtype
        .checked_storage_bytes(u64::from(row_width));

    row_ranges
        .iter()
        .map(
            |&RowRange {
                 first_row,
                 row_count,
             }| {
                let byte_range_exceeds_u64 =
                    WeightUploadEncoderError::WeightRowByteRangeExceedsU64 {
                        tensor_name: tensor_name.to_owned(),
                        first_row,
                        row_count,
                        row_width,
                    };

                row_byte_count
                    .and_then(|row_byte_count| {
                        row_byte_count
                            .checked_mul(u64::from(first_row))
                            .and_then(|offset| {
                                row_byte_count
                                    .checked_mul(u64::from(row_count))
                                    .map(|length| TensorByteRange { offset, length })
                            })
                    })
                    .ok_or(byte_range_exceeds_u64)
            },
        )
        .collect::<Result<Vec<TensorByteRange>, WeightUploadEncoderError>>()
        .and_then(|byte_ranges| {
            located_tensor
                .read_ranges(&byte_ranges)
                .map_err(WeightUploadEncoderError::WeightTensorNotReadable)
        })
}

fn encoded_tensor_rows(
    tensor_name: &str,
    row_width: NonZeroU32,
    row_ranges: &[RowRange],
    device_format: DeviceWeightFormat,
    checkpoint: &ValidatedSafetensorsCheckpoint,
) -> Result<Vec<u8>, WeightUploadEncoderError> {
    located_tensor(tensor_name, checkpoint).and_then(|located_tensor| {
        let dtype = located_tensor.schema_entry.dtype;

        selected_row_bytes(tensor_name, located_tensor, row_width.get(), row_ranges).and_then(
            |row_bytes| match device_format {
                DeviceWeightFormat::Bf16 => {
                    let not_exact_in_bf16 = WeightUploadEncoderError::WeightNotExactInBf16 {
                        tensor_name: tensor_name.to_owned(),
                    };

                    dtype.exact_bf16_bytes(row_bytes).ok_or(not_exact_in_bf16)
                }
                DeviceWeightFormat::F32 => {
                    let bytes_not_decodable = WeightUploadEncoderError::WeightBytesNotDecodable {
                        tensor_name: tensor_name.to_owned(),
                    };

                    dtype.exact_f32_bytes(row_bytes).ok_or(bytes_not_decodable)
                }
                DeviceWeightFormat::StoredBytes => Ok(row_bytes),
                DeviceWeightFormat::F64 => {
                    decoded_values(tensor_name, dtype, &row_bytes).map(|values| {
                        values
                            .iter()
                            .flat_map(|&value| f64::from(value).to_le_bytes())
                            .collect()
                    })
                }
            },
        )
    })
}

/// # Errors
///
/// Returns the [`WeightUploadEncoderError`] of a tensor that is missing, unreadable or not decodable, of rows whose byte range exceeds 64 bits, of values BF16 cannot hold exactly, or of NVFP4 input global scales that are absent, differ, are not positive and finite, or are not encoded before their accumulator scales.
pub fn encoded_weight_upload(
    source: &WeightUploadSource,
    region_byte_count: usize,
    checkpoint: &ValidatedSafetensorsCheckpoint,
    input_global_scale_by_its_tensor_name: &mut BTreeMap<String, Nvfp4InputGlobalScale>,
) -> Result<Vec<u8>, WeightUploadEncoderError> {
    match source {
        WeightUploadSource::DeltaRuleDecayRates { a_log_tensor_name } => {
            decoded_tensor_values(a_log_tensor_name, checkpoint).map(|a_logs| {
                a_logs
                    .iter()
                    .flat_map(|&a_log| f64::from(a_log).exp().to_le_bytes())
                    .collect()
            })
        }
        WeightUploadSource::Nvfp4InputGlobalScales {
            projections_by_shared_input,
        } => nvfp4_input_global_scale_bytes(
            projections_by_shared_input,
            checkpoint,
            input_global_scale_by_its_tensor_name,
        ),
        WeightUploadSource::Nvfp4AccumulatorScales { projections } => {
            nvfp4_accumulator_scale_bytes(
                projections,
                checkpoint,
                input_global_scale_by_its_tensor_name,
            )
        }
        WeightUploadSource::NormScales {
            tensor_name,
            weight_form,
        } => decoded_tensor_values(tensor_name, checkpoint)
            .map(|weights| F32Dtype.encode_from_f32(&weight_form.scales(&weights))),
        WeightUploadSource::RotaryInverseFrequencies(RotaryPositionEmbeddingLayout {
            base,
            rotated_dimensions_per_head,
        }) => Ok(
            RotaryInverseFrequencies::new(*base, rotated_dimensions_per_head.get())
                .values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        WeightUploadSource::ConcatenatedTensorRows {
            tensor_row_ranges,
            row_width,
            device_format,
        } => tensor_row_ranges
            .iter()
            .map(
                |TensorRowRanges {
                     tensor_name,
                     row_ranges,
                 }| {
                    encoded_tensor_rows(
                        tensor_name,
                        *row_width,
                        row_ranges,
                        *device_format,
                        checkpoint,
                    )
                },
            )
            .collect::<Result<Vec<Vec<u8>>, WeightUploadEncoderError>>()
            .map(|tensors| tensors.concat()),
        WeightUploadSource::TensorRows {
            tensor_name,
            row_width,
            row_ranges,
            device_format,
        } => encoded_tensor_rows(
            tensor_name,
            *row_width,
            row_ranges,
            *device_format,
            checkpoint,
        ),
        WeightUploadSource::Zeros => Ok(vec![0; region_byte_count]),
    }
}
