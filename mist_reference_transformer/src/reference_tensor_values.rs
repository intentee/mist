use std::collections::BTreeMap;
use std::path::PathBuf;
use std::slice;

use mist_decoder_layout::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_decoder_layout::rms_norm_layout::RmsNormLayout;
use mist_decoder_layout::unquantized_projection_weights::UnquantizedProjectionWeights;
use mist_nvfp4_reference::nvfp4_rows::Nvfp4Rows;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;

use crate::dense_matrix::DenseMatrix;
use crate::reference_dimension::reference_dimension;
use crate::reference_tensor_bytes::ReferenceTensorBytes;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;

pub struct ReferenceTensorValues {
    pub tensors: BTreeMap<String, ReferenceTensorBytes>,
}

impl ReferenceTensorValues {
    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::CheckpointNotLoadable`] when the shards do not hold the tensors of the schemas, or their values cannot be read.
    pub fn read(
        checkpoint_tensor_schemas: &dyn CheckpointTensorSchemas,
        shard_paths: &[PathBuf],
    ) -> Result<Self, ReferenceTransformerError> {
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            checkpoint_tensor_schemas,
            shard_paths,
        )
        .and_then(|ValidatedSafetensorsCheckpoint { tensors }| {
            tensors
                .into_iter()
                .map(|located_tensor| {
                    located_tensor.read_bytes().map(|bytes| {
                        (
                            located_tensor.schema_entry.name,
                            ReferenceTensorBytes {
                                dtype: located_tensor.schema_entry.dtype,
                                bytes,
                            },
                        )
                    })
                })
                .collect()
        })
        .map(|tensors| Self { tensors })
        .map_err(ReferenceTransformerError::CheckpointNotLoadable)
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a synthetic shard of the schemas that cannot be generated, written or read.
    pub fn read_synthetic_shard(
        checkpoint_tensor_schemas: &dyn CheckpointTensorSchemas,
    ) -> Result<Self, ReferenceTransformerError> {
        SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(checkpoint_tensor_schemas)
            .map_err(ReferenceTransformerError::SyntheticShardNotGenerated)
            .and_then(|contents| {
                WrittenShard::write(&contents)
                    .map_err(ReferenceTransformerError::SyntheticShardNotWritten)
            })
            .and_then(|WrittenShard { path, .. }| {
                Self::read(checkpoint_tensor_schemas, slice::from_ref(&path))
            })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TensorMissing`] when no values of the tensor are left.
    pub fn take(&mut self, name: String) -> Result<Vec<f64>, ReferenceTransformerError> {
        self.take_tensor_bytes(name.clone())
            .and_then(|ReferenceTensorBytes { dtype, bytes }| {
                dtype
                    .decode_to_f64(&bytes)
                    .ok_or(ReferenceTransformerError::TensorBytesNotDecodable { name })
            })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TensorMissing`] when no values of the tensor are left.
    pub fn take_matrix(
        &mut self,
        name: String,
        column_count: usize,
    ) -> Result<DenseMatrix, ReferenceTransformerError> {
        self.take(name)
            .map(|values| DenseMatrix::from_row_major(&values, column_count))
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a packed weight, block scale or global scale that is missing or cannot be decompressed.
    pub fn take_nvfp4_matrix(
        &mut self,
        nvfp4_weights: &Nvfp4ProjectionWeights,
        column_count: usize,
    ) -> Result<DenseMatrix, ReferenceTransformerError> {
        let packed_rows = self.take_tensor_bytes(nvfp4_weights.packed_tensor_name())?;
        let block_scale_rows = self.take_tensor_bytes(nvfp4_weights.block_scale_tensor_name())?;
        let global_scale_name = nvfp4_weights.global_scale_tensor_name();
        let global_scale = self
            .take_tensor_bytes(global_scale_name.clone())
            .and_then(|ReferenceTensorBytes { dtype, bytes }| {
                let not_decodable = ReferenceTransformerError::TensorBytesNotDecodable {
                    name: global_scale_name.clone(),
                };

                dtype.decode_to_f32(&bytes).ok_or(not_decodable)
            })
            .and_then(|values| {
                <[f32; 1]>::try_from(values).map_err(|values| {
                    ReferenceTransformerError::GlobalScaleTensorValueCountNotOne {
                        name: global_scale_name.clone(),
                        value_count: values.len(),
                    }
                })
            })
            .map(|[global_scale]| global_scale)?;

        Nvfp4Rows {
            packed_rows: packed_rows.bytes,
            block_scale_rows: block_scale_rows.bytes,
            global_scale,
            input_column_count: column_count,
        }
        .decompressed_values()
        .ok_or_else(|| ReferenceTransformerError::Nvfp4WeightNotDecompressed {
            module_name: nvfp4_weights.module_name.clone(),
        })
        .map(|values| {
            DenseMatrix::from_row_major(
                &values.into_iter().map(f64::from).collect::<Vec<f64>>(),
                column_count,
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a projection whose tensor or low-rank factor is missing, or whose input width or rank does not fit `usize`.
    pub fn take_projection(
        &mut self,
        ProjectionLayout {
            weights,
            shape: ProjectionShape { input_width, .. },
        }: &ProjectionLayout,
    ) -> Result<DenseMatrix, ReferenceTransformerError> {
        reference_dimension(*input_width).and_then(|column_count| match weights {
            ProjectionWeights::Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights {
                module_name,
            }) => Err(
                ReferenceTransformerError::Fp8E4m3ActivationQuantizationUnsupported {
                    module_name: module_name.clone(),
                },
            ),
            ProjectionWeights::Nvfp4(Nvfp4ProjectionWeights { module_name, .. }) => Err(
                ReferenceTransformerError::Nvfp4ActivationQuantizationUnsupported {
                    module_name: module_name.clone(),
                },
            ),
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation,
            }) => self.take_unquantized_matrix(tensor_name, adaptation, column_count),
        })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TensorMissing`] when no values of the norm's weight are left.
    pub fn take_rms_norm(
        &mut self,
        RmsNormLayout {
            weight_tensor_name,
            weight_form,
            epsilon,
        }: &RmsNormLayout,
    ) -> Result<RmsNorm, ReferenceTransformerError> {
        self.take(weight_tensor_name.clone()).map(|weight| RmsNorm {
            weight: weight_form.scales(&weight),
            epsilon: *epsilon,
        })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TensorMissing`] when no bytes of the tensor are left.
    pub fn take_tensor_bytes(
        &mut self,
        name: String,
    ) -> Result<ReferenceTensorBytes, ReferenceTransformerError> {
        self.tensors
            .remove(&name)
            .ok_or(ReferenceTransformerError::TensorMissing { name })
    }

    fn take_unquantized_matrix(
        &mut self,
        tensor_name: &str,
        adaptation: &ProjectionAdaptation,
        column_count: usize,
    ) -> Result<DenseMatrix, ReferenceTransformerError> {
        {
            self.take_matrix(tensor_name.to_owned(), column_count)
                .and_then(|weight| match adaptation {
                    ProjectionAdaptation::LowRank(low_rank_adaptation) => {
                        let LowRankAdaptation {
                            down_tensor_name,
                            up_tensor_name,
                            rank,
                            scale,
                        } = low_rank_adaptation.as_ref();

                        reference_dimension(*rank).and_then(|rank| {
                            self.take_matrix(down_tensor_name.clone(), column_count)
                                .and_then(|down| {
                                    self.take_matrix(up_tensor_name.clone(), rank)
                                        .map(|up| weight.low_rank_updated(&up, &down, *scale))
                                })
                        })
                    }
                    ProjectionAdaptation::Unadapted => Ok(weight),
                })
        }
    }
}
