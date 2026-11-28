#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5LayerTensor {
    InputLayernorm,
    PostAttentionLayernorm,
    MlpGateProj,
    MlpUpProj,
    MlpDownProj,
    SelfAttnQProj,
    SelfAttnKProj,
    SelfAttnVProj,
    SelfAttnOProj,
    SelfAttnQNorm,
    SelfAttnKNorm,
    SelfAttnKScale,
    SelfAttnVScale,
    LinearAttnInProjQkv,
    LinearAttnInProjZ,
    LinearAttnInProjB,
    LinearAttnInProjA,
    LinearAttnConv1d,
    LinearAttnDtBias,
    LinearAttnALog,
    LinearAttnNorm,
    LinearAttnOutProj,
}

impl Qwen3_5LayerTensor {
    #[must_use]
    pub const fn module_path_in_layer(self) -> &'static str {
        match self {
            Self::InputLayernorm => "input_layernorm",
            Self::PostAttentionLayernorm => "post_attention_layernorm",
            Self::MlpGateProj => "mlp.gate_proj",
            Self::MlpUpProj => "mlp.up_proj",
            Self::MlpDownProj => "mlp.down_proj",
            Self::SelfAttnQProj => "self_attn.q_proj",
            Self::SelfAttnKProj => "self_attn.k_proj",
            Self::SelfAttnVProj => "self_attn.v_proj",
            Self::SelfAttnOProj => "self_attn.o_proj",
            Self::SelfAttnQNorm => "self_attn.q_norm",
            Self::SelfAttnKNorm => "self_attn.k_norm",
            Self::SelfAttnKScale | Self::SelfAttnVScale => "self_attn",
            Self::LinearAttnInProjQkv => "linear_attn.in_proj_qkv",
            Self::LinearAttnInProjZ => "linear_attn.in_proj_z",
            Self::LinearAttnInProjB => "linear_attn.in_proj_b",
            Self::LinearAttnInProjA => "linear_attn.in_proj_a",
            Self::LinearAttnConv1d => "linear_attn.conv1d",
            Self::LinearAttnDtBias | Self::LinearAttnALog => "linear_attn",
            Self::LinearAttnNorm => "linear_attn.norm",
            Self::LinearAttnOutProj => "linear_attn.out_proj",
        }
    }

    #[must_use]
    pub const fn parameter_name(self) -> &'static str {
        match self {
            Self::InputLayernorm
            | Self::PostAttentionLayernorm
            | Self::MlpGateProj
            | Self::MlpUpProj
            | Self::MlpDownProj
            | Self::SelfAttnQProj
            | Self::SelfAttnKProj
            | Self::SelfAttnVProj
            | Self::SelfAttnOProj
            | Self::SelfAttnQNorm
            | Self::SelfAttnKNorm
            | Self::LinearAttnInProjQkv
            | Self::LinearAttnInProjZ
            | Self::LinearAttnInProjB
            | Self::LinearAttnInProjA
            | Self::LinearAttnConv1d
            | Self::LinearAttnNorm
            | Self::LinearAttnOutProj => "weight",
            Self::SelfAttnKScale => "k_scale",
            Self::SelfAttnVScale => "v_scale",
            Self::LinearAttnDtBias => "dt_bias",
            Self::LinearAttnALog => "A_log",
        }
    }
}
