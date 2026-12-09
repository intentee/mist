use std::fmt::Debug;

use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::model_architecture_error::ModelArchitectureError;

pub trait ModelArchitecture: Debug + Sync {
    /// # Errors
    ///
    /// Returns the [`ModelArchitectureError`] of an architecture whose decoder layout or tensor schemas cannot be derived.
    fn decoder_layout_and_tensor_schemas(
        &self,
    ) -> Result<DecoderLayoutAndTensorSchemas, ModelArchitectureError>;

    /// # Errors
    ///
    /// Returns the [`ModelArchitectureError`] of an architecture whose layer count, key or value width, or KV cache elements or bytes per token overflow u64.
    fn kv_cache_bytes_per_token(&self) -> Result<u64, ModelArchitectureError>;

    /// # Errors
    ///
    /// Returns the [`ModelArchitectureError`] of an architecture whose recurrent state dimensions are invalid or overflow.
    fn recurrent_state_bytes_per_sequence(&self) -> Result<u64, ModelArchitectureError>;
}

impl ModelArchitecture for Qwen3Architecture {
    fn decoder_layout_and_tensor_schemas(
        &self,
    ) -> Result<DecoderLayoutAndTensorSchemas, ModelArchitectureError> {
        Self::decoder_layout_and_tensor_schemas(self).map_err(ModelArchitectureError::Qwen3)
    }

    fn kv_cache_bytes_per_token(&self) -> Result<u64, ModelArchitectureError> {
        Self::kv_cache_bytes_per_token(self).map_err(ModelArchitectureError::Qwen3)
    }

    fn recurrent_state_bytes_per_sequence(&self) -> Result<u64, ModelArchitectureError> {
        Ok(0)
    }
}

impl ModelArchitecture for Qwen3_5Architecture {
    fn decoder_layout_and_tensor_schemas(
        &self,
    ) -> Result<DecoderLayoutAndTensorSchemas, ModelArchitectureError> {
        Self::decoder_layout_and_tensor_schemas(self).map_err(ModelArchitectureError::Qwen3_5)
    }

    fn kv_cache_bytes_per_token(&self) -> Result<u64, ModelArchitectureError> {
        Self::kv_cache_bytes_per_token(self).map_err(ModelArchitectureError::Qwen3_5)
    }

    fn recurrent_state_bytes_per_sequence(&self) -> Result<u64, ModelArchitectureError> {
        Self::recurrent_state_bytes_per_sequence(self).map_err(ModelArchitectureError::Qwen3_5)
    }
}
