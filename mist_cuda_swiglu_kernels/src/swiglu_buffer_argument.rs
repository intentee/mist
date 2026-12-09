#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SwigluBufferArgument {
    SwigluAndQuantizeNvfp4RowsBlockScaleRows,
    SwigluAndQuantizeNvfp4RowsGateRows,
    SwigluAndQuantizeNvfp4RowsInputGlobalScale,
    SwigluAndQuantizeNvfp4RowsPackedCodeRows,
    SwigluAndQuantizeNvfp4RowsUpRows,
    SwigluRowsGateRows,
    SwigluRowsOutputRows,
    SwigluRowsUpRows,
}
