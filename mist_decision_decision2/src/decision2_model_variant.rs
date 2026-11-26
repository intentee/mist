use mist_model_variant::model_variant::ModelVariant;

use crate::decision2_head_layout::Decision2HeadLayout;
use crate::decision2_prompt_format::Decision2PromptFormat;

pub trait Decision2ModelVariant: ModelVariant {
    fn head_layout(&self) -> &Decision2HeadLayout;

    fn prompt_format(&self) -> &Decision2PromptFormat;

    fn readout_temperature(&self) -> f64;
}
