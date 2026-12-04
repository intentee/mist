#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5LmHead {
    NotInModel,
    TiedToEmbedding,
    Untied,
}
