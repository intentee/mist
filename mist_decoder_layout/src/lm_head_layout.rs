#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LmHeadLayout {
    TiedToEmbedding,
    Untied { tensor_name: String },
}
