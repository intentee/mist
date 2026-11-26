use thiserror::Error;

#[derive(Debug, Error)]
pub enum SupportedModelsError {
    #[error("{served_model_id} decides between options and does not generate text")]
    NotAGenerationModel { served_model_id: &'static str },
    #[error(
        "{requested_served_model_id} is not a supported model; supported models are {supported_served_model_ids:?}"
    )]
    UnsupportedModel {
        requested_served_model_id: String,
        supported_served_model_ids: Vec<&'static str>,
    },
}
