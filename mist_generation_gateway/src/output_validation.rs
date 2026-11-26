use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

pub enum OutputValidation {
    JsonSchema {
        validator: JsonSchemaOutputValidator,
    },
    NotRequested,
}
