#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelDynamicSharedMemory {
    Unused,
    SizedByModuleSymbol,
}
