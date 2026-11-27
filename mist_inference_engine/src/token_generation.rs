use crate::generated_token::GeneratedToken;
use crate::output_token::OutputToken;

pub enum TokenGeneration {
    Output(OutputToken),
    Stop { stop_token: GeneratedToken },
}
