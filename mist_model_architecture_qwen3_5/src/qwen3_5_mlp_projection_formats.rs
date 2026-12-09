use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5MlpProjectionFormats {
    Uniform(ProjectionFormat),
    ChangingAtLayer {
        first_format: ProjectionFormat,
        first_layer_of_second_format: usize,
        second_format: ProjectionFormat,
    },
}

impl Qwen3_5MlpProjectionFormats {
    #[must_use]
    pub const fn of_layer(self, layer_index: usize) -> ProjectionFormat {
        match self {
            Self::Uniform(format) => format,
            Self::ChangingAtLayer {
                first_format,
                first_layer_of_second_format,
                second_format,
            } => {
                if layer_index < first_layer_of_second_format {
                    first_format
                } else {
                    second_format
                }
            }
        }
    }
}
