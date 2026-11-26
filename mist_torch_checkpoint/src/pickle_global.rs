#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PickleGlobal {
    FloatStorage,
    OrderedDict,
    RebuildTensorV2,
}
