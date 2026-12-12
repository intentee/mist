use mist_generation_over_engine_client::output_format::OutputFormat;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

pub struct StructuredOutputPlan {
    pub output_format: OutputFormat,
    pub content_json_validator: Option<JsonSchemaOutputValidator>,
}
