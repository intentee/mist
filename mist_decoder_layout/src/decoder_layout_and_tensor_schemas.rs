use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;

use crate::decoder_layout::DecoderLayout;

#[derive(Clone, Debug)]
pub struct DecoderLayoutAndTensorSchemas {
    pub decoder_layout: DecoderLayout,
    pub tensor_schemas: ConsumedAndIgnoredTensorSchemas,
}
