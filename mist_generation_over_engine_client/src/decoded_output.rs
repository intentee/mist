use mist_incremental_text_decoder::decoded_token::DecodedToken;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedOutput {
    pub tokens: Vec<DecodedToken>,
    pub trailing_text: Option<String>,
}
