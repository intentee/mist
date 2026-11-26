use crate::model_variant::ModelVariant;

pub trait GenerationModelVariant: ModelVariant {
    fn end_of_generation_token_texts(&self) -> &'static [&'static str];
}
