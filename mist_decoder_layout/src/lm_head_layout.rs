use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LmHeadLayout {
    NotInModel,
    TiedToEmbedding,
    Untied { tensor_name: String },
}

impl MapTensorNames for LmHeadLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::NotInModel => Ok(Self::NotInModel),
            Self::TiedToEmbedding => Ok(Self::TiedToEmbedding),
            Self::Untied { tensor_name } => tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self::Untied { tensor_name }),
        }
    }
}
