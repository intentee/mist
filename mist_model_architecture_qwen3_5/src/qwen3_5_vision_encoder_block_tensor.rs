#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5VisionEncoderBlockTensor {
    AttnProjBias,
    AttnProjWeight,
    AttnQkvBias,
    AttnQkvWeight,
    MlpLinearFc1Bias,
    MlpLinearFc1Weight,
    MlpLinearFc2Bias,
    MlpLinearFc2Weight,
    Norm1Bias,
    Norm1Weight,
    Norm2Bias,
    Norm2Weight,
}

impl Qwen3_5VisionEncoderBlockTensor {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::AttnProjBias => "attn.proj.bias",
            Self::AttnProjWeight => "attn.proj.weight",
            Self::AttnQkvBias => "attn.qkv.bias",
            Self::AttnQkvWeight => "attn.qkv.weight",
            Self::MlpLinearFc1Bias => "mlp.linear_fc1.bias",
            Self::MlpLinearFc1Weight => "mlp.linear_fc1.weight",
            Self::MlpLinearFc2Bias => "mlp.linear_fc2.bias",
            Self::MlpLinearFc2Weight => "mlp.linear_fc2.weight",
            Self::Norm1Bias => "norm1.bias",
            Self::Norm1Weight => "norm1.weight",
            Self::Norm2Bias => "norm2.bias",
            Self::Norm2Weight => "norm2.weight",
        }
    }
}
