use crate::pickle_value::PickleValue;

pub enum PickleStep {
    Continue,
    Stopped(PickleValue),
}
