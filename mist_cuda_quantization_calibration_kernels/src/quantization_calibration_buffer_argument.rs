#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantizationCalibrationBufferArgument {
    AccumulateRunningAbsoluteMaximumOfRowsMaximum,
    AccumulateRunningAbsoluteMaximumOfRowsRows,
    AccumulateUpperTriangleOfColumnGramGram,
    AccumulateUpperTriangleOfColumnGramRows,
    ScatterRowsDestinationRowIndices,
    ScatterRowsDestinationRows,
    ScatterRowsRows,
}
