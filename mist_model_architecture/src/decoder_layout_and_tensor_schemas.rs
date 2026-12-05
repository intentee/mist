use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;

#[derive(Clone, Debug)]
pub struct DecoderLayoutAndTensorSchemas {
    pub decoder_layout: DecoderLayout,
    pub tensor_schemas: ConsumedAndIgnoredTensorSchemas,
}
