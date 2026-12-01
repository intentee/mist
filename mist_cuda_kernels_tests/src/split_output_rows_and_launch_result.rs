#[derive(Clone, Debug)]
pub struct SplitOutputRowsAndLaunchResult<TLaunchResult> {
    pub segment_rows: Vec<Vec<f64>>,
    pub launch_result: TLaunchResult,
}
