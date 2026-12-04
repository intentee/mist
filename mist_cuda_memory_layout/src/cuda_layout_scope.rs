use crate::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaLayoutScope {
    WholeModel,
    SingleLayer(CudaActivationStoreAndKvPageSize),
}
