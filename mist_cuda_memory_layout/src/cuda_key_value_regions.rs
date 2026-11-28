use crate::cuda_kv_cache_element_regions::CudaKvCacheElementRegions;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKeyValueRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    pub keys: TLayerKeyOrValueSliceOfEveryKvPage,
    pub values: TLayerKeyOrValueSliceOfEveryKvPage,
    pub element: CudaKvCacheElementRegions,
}
