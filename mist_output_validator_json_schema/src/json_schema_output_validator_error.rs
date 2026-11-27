use jsonschema::Draft;
use jsonschema::ValidationError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum JsonSchemaOutputValidatorError {
    #[error("the generated output is not a JSON document")]
    OutputNotJson(#[source] serde_json::Error),
    #[error("the generated output violates the JSON Schema")]
    OutputViolatesSchema(#[source] Box<ValidationError<'static>>),
    #[error("the JSON Schema declares {declared_draft:?}, not draft 2020-12")]
    SchemaDraftNotSupported { declared_draft: Draft },
    #[error("the JSON Schema cannot be compiled")]
    SchemaNotCompilable(#[source] Box<ValidationError<'static>>),
}
