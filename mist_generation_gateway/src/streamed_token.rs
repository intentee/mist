use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_inference_engine::generated_token::GeneratedToken;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamedToken {
    pub generated_token: GeneratedToken,
    pub decoded_token: DecodedToken,
}
