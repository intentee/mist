#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GptqBufferArgument {
    AccumulateGptqBlockErrorsIntoPendingUpdatesHessianUpperCholeskyFactor,
    AccumulateGptqBlockErrorsIntoPendingUpdatesPendingUpdates,
    AccumulateGptqBlockErrorsIntoPendingUpdatesUnsweptWeightsAndSweptErrors,
    CholeskyBlockMatrix,
    FactorCholeskyDiagonalBlockFailedPivotRow,
    RoundDoublesToFloatsDoubles,
    RoundDoublesToFloatsFloats,
    SweepGptqColumnBlockCodes,
    SweepGptqColumnBlockColumnOfEachPosition,
    SweepGptqColumnBlockGroupScales,
    SweepGptqColumnBlockHessianUpperCholeskyFactor,
    SweepGptqColumnBlockPendingUpdates,
    SweepGptqColumnBlockUnsweptWeightsAndSweptErrors,
}
