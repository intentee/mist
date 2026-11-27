use crate::kev_pointer_head_tensor::KevPointerHeadTensor;

pub enum KevPointerHeadEntry {
    Head { tensors: Vec<KevPointerHeadTensor> },
    IntKeyed,
    IntValued { key: &'static str },
    Temperature(f64),
}
