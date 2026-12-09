#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationQuantizationBufferArgument {
    QuantizeFp8E4m3TokenRowsCodeRows,
    QuantizeFp8E4m3TokenRowsInputRows,
    QuantizeFp8E4m3TokenRowsTokenScales,
    QuantizeNvfp4TokenRowsBlockScaleRows,
    QuantizeNvfp4TokenRowsInputGlobalScale,
    QuantizeNvfp4TokenRowsInputRows,
    QuantizeNvfp4TokenRowsPackedCodeRows,
}
