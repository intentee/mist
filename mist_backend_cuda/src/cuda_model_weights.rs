use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;

pub struct CudaModelWeights {
    pub decoder_layout: DecoderLayout,
    pub checkpoint: ValidatedSafetensorsCheckpoint,
}
