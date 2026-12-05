use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

pub struct CudaModelWeights {
    pub decoder_layout: DecoderLayout,
    pub checkpoint: ValidatedSafetensorsCheckpoint,
}
