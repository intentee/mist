use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5ProjectionFormats {
    pub full_attention: ProjectionFormat,
    pub linear_attention: ProjectionFormat,
    pub linear_attention_decay_and_beta: ProjectionFormat,
}
