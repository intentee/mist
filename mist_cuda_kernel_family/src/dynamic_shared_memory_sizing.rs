#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DynamicSharedMemorySizing {
    Unused,
    ReadFromModuleSymbol,
}
