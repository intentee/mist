#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3LayerTensor {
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
}

impl Qwen3LayerTensor {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::InputLayernorm => "input_layernorm.weight",
            Self::PostAttentionLayernorm => "post_attention_layernorm.weight",
            Self::MlpGateProj => "mlp.gate_proj.weight",
            Self::MlpUpProj => "mlp.up_proj.weight",
            Self::MlpDownProj => "mlp.down_proj.weight",
            Self::SelfAttnQProj => "self_attn.q_proj.weight",
            Self::SelfAttnKProj => "self_attn.k_proj.weight",
            Self::SelfAttnVProj => "self_attn.v_proj.weight",
            Self::SelfAttnOProj => "self_attn.o_proj.weight",
            Self::SelfAttnQNorm => "self_attn.q_norm.weight",
            Self::SelfAttnKNorm => "self_attn.k_norm.weight",
        }
    }
}
