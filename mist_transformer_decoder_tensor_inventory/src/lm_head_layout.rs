#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LmHeadLayout {
    NotInModel,
    TiedToEmbedding,
    Untied { tensor_name: String },
}
