use crate::commit_ple_convolution_history::CommitPleConvolutionHistory;
use crate::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use crate::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use crate::signed_sqrt_gate::SignedSqrtGate;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4PleLaunch {
    CommitPleConvolutionHistory(CommitPleConvolutionHistory),
    DequantizeFp8NgramRows(DequantizeFp8NgramRows),
    DilatedConv1dSiluAdd(DilatedConv1dSiluAdd),
    SignedSqrtGate(SignedSqrtGate),
}
