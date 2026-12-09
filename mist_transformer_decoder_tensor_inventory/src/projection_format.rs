use crate::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionFormat {
    Fp8E4m3PerOutputChannel,
    Nvfp4(Nvfp4WeightGlobalScaleForm),
    Unquantized,
}
