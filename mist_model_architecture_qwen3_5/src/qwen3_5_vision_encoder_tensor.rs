#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5VisionEncoderTensor {
    MergerLinearFc1Bias,
    MergerLinearFc1Weight,
    MergerLinearFc2Bias,
    MergerLinearFc2Weight,
    MergerNormBias,
    MergerNormWeight,
    PatchEmbedProjBias,
    PatchEmbedProjWeight,
    PosEmbedWeight,
}

impl Qwen3_5VisionEncoderTensor {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::MergerLinearFc1Bias => "merger.linear_fc1.bias",
            Self::MergerLinearFc1Weight => "merger.linear_fc1.weight",
            Self::MergerLinearFc2Bias => "merger.linear_fc2.bias",
            Self::MergerLinearFc2Weight => "merger.linear_fc2.weight",
            Self::MergerNormBias => "merger.norm.bias",
            Self::MergerNormWeight => "merger.norm.weight",
            Self::PatchEmbedProjBias => "patch_embed.proj.bias",
            Self::PatchEmbedProjWeight => "patch_embed.proj.weight",
            Self::PosEmbedWeight => "pos_embed.weight",
        }
    }
}
