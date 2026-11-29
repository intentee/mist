use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;

#[must_use]
pub fn tensor_row_sources(
    CudaMemoryLayout { weight_uploads, .. }: &CudaMemoryLayout,
    wanted_tensor_name: &str,
) -> Vec<WeightUploadSource> {
    weight_uploads
        .iter()
        .filter(|WeightUpload { source, .. }| match source {
            WeightUploadSource::TensorRows { tensor_name, .. } => tensor_name == wanted_tensor_name,
            WeightUploadSource::ConcatenatedTensorRows { .. }
            | WeightUploadSource::DeltaRuleDecayRates { .. }
            | WeightUploadSource::Nvfp4InputGlobalScales { .. }
            | WeightUploadSource::Nvfp4AccumulatorScales { .. }
            | WeightUploadSource::NormScales { .. }
            | WeightUploadSource::RotaryInverseFrequencies(_)
            | WeightUploadSource::Zeros => false,
        })
        .map(|WeightUpload { source, .. }| source.clone())
        .collect()
}
