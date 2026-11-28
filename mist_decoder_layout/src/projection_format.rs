use crate::nvfp4_global_scale_form::Nvfp4GlobalScaleForm;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionFormat {
    Fp8E4m3PerOutputChannel,
    Nvfp4(Nvfp4GlobalScaleForm),
    Unquantized,
}
