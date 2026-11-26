use mist_cuda_build::cuda_build_error::CudaBuildError;
use mist_cuda_build::cuda_gpu_architecture::CudaGpuArchitecture;
use mist_cuda_build::nvcc_cubin_compilation::NvccCubinCompilation;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

#[test]
fn source_with_a_warning_is_not_compiled() {
    let source = WrittenTemporaryFile::write(
        "warns.cu",
        b"extern \"C\" __global__ void warns() { int unused = 0; }\n",
    )
    .unwrap();

    assert!(matches!(
        NvccCubinCompilation {
            source_path: source.path.clone(),
            cubin_path: source.directory.path().join("warns.cubin"),
            gpu_architecture: CudaGpuArchitecture::Sm120,
        }
        .compile(),
        Err(CudaBuildError::SourceNotCompiled { source_path, status })
            if source_path == source.path && !status.success()
    ));
}
