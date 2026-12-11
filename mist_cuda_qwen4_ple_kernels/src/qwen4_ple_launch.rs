use crate::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use crate::ple_dilated_conv1d_silu_add::PleDilatedConv1dSiluAdd;
use crate::ple_signed_sqrt_gate::PleSignedSqrtGate;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4PleLaunch {
    DequantizeFp8NgramRows(DequantizeFp8NgramRows),
    PleDilatedConv1dSiluAdd(PleDilatedConv1dSiluAdd),
    PleSignedSqrtGate(PleSignedSqrtGate),
}
