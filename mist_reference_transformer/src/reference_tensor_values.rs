use std::collections::BTreeMap;
use std::path::PathBuf;
use std::slice;

use mist_decoder_layout::low_rank_adaptation::LowRankAdaptation;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::rms_norm_layout::RmsNormLayout;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;

use crate::dense_matrix::DenseMatrix;
use crate::reference_dimension::reference_dimension;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;

pub struct ReferenceTensorValues {
    pub values: BTreeMap<String, Vec<f64>>,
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
                    located_tensor
                        .read_values()
                        .map(|values| (located_tensor.schema_entry.name, values))
                })
                .collect()
        })
        .map(|values| Self { values })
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
        self.values
            .remove(&name)
            .ok_or(ReferenceTransformerError::TensorMissing { name })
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
    /// Returns the [`ReferenceTransformerError`] of a projection whose tensor or low-rank factor is missing, or whose input width or rank does not fit `usize`.
    pub fn take_projection(
        &mut self,
        ProjectionLayout {
            tensor_name,
            shape: ProjectionShape { input_width, .. },
            adaptation,
        }: &ProjectionLayout,
    ) -> Result<DenseMatrix, ReferenceTransformerError> {
        reference_dimension(*input_width).and_then(|column_count| {
            self.take_matrix(tensor_name.clone(), column_count)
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
}
