use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

use crate::tiny_clef::TinyClef;
use crate::tiny_clef_error::TinyClefError;

pub struct TinyClefCheckpoint {
    pub backbone_shard: WrittenShard,
    pub head_shard: WrittenShard,
}

impl TinyClefCheckpoint {
    /// # Errors
    ///
    /// Returns the [`TinyClefError`] of a tiny Clef backbone or head shard that cannot be generated or written.
    pub fn write(
        TinyClef {
            architecture,
            head_layout,
        }: &TinyClef,
    ) -> Result<Self, TinyClefError> {
        let DecoderLayoutAndTensorSchemas {
            tensor_schemas: backbone_tensor_schemas,
            ..
        } = architecture
            .checked_decoder_layout_and_tensor_schemas()
            .ok_or(TinyClefError::BackboneLayoutAndSchemasNotDerivable)?;
        let head_tensor_schemas = head_layout
            .checked_tensor_schemas()
            .ok_or(TinyClefError::HeadSchemaArithmeticOverflow)?;
        let backbone_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&backbone_tensor_schemas)
                .map_err(TinyClefError::ShardNotGenerated)?,
        )
        .map_err(TinyClefError::ShardNotWritten)?;
        let head_shard = WrittenShard::write(
            &SyntheticSafetensorsShard { seed: 3 }
                .generate_contents(&head_tensor_schemas)
                .map_err(TinyClefError::ShardNotGenerated)?,
        )
        .map_err(TinyClefError::ShardNotWritten)?;

        Ok(Self {
            backbone_shard,
            head_shard,
        })
    }
}
