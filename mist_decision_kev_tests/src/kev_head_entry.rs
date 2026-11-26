use crate::kev_head_tensor::KevHeadTensor;

pub enum KevHeadEntry {
    Head { tensors: Vec<KevHeadTensor> },
    IntKeyed,
    IntValued { key: &'static str },
    Temperature(f64),
}
