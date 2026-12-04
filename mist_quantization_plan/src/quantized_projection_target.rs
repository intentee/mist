use mist_decoder_layout::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantizedProjectionTarget {
    Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights),
    Nvfp4(Nvfp4ProjectionWeights),
}
