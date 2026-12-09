use std::ffi::c_void;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use crate::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use crate::quantization_calibration_kernel::QuantizationCalibrationKernel;
use crate::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;
use crate::quantization_calibration_launch::QuantizationCalibrationLaunch;
use crate::scatter_rows::ScatterRows;

#[derive(Debug)]
pub struct QuantizationCalibrationKernels {
    kernels: LoadedCudaKernelFamily<QuantizationCalibrationKernel>,
}

impl QuantizationCalibrationKernels {
    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, QuantizationCalibrationKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(QuantizationCalibrationKernelsError::KernelsNotLoaded)
    }

    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of a buffer too small for its rows or running maximum, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn accumulate_running_absolute_maximum_of_rows(
        &self,
        device: &CudaDevice,
        accumulate_running_absolute_maximum_of_rows: AccumulateRunningAbsoluteMaximumOfRows,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &QuantizationCalibrationLaunch::AccumulateRunningAbsoluteMaximum(
                accumulate_running_absolute_maximum_of_rows,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of columns that are not whole tiles, of a buffer too small for its rows or Gram matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn accumulate_upper_triangle_of_column_gram(
        &self,
        device: &CudaDevice,
        accumulate_upper_triangle_of_column_gram: AccumulateUpperTriangleOfColumnGram,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &QuantizationCalibrationLaunch::AccumulateGram(
                accumulate_upper_triangle_of_column_gram,
            ),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &QuantizationCalibrationLaunch,
        planned: PlannedKernelLaunch<QuantizationCalibrationKernel>,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        match *launch {
            QuantizationCalibrationLaunch::AccumulateGram(arguments) => {
                self.launch_accumulate_upper_triangle_of_column_gram(device, arguments, planned)
            }
            QuantizationCalibrationLaunch::AccumulateRunningAbsoluteMaximum(arguments) => {
                self.launch_accumulate_running_absolute_maximum_of_rows(device, arguments, planned)
            }
            QuantizationCalibrationLaunch::Scatter(arguments) => {
                self.launch_scatter_rows(device, arguments, planned)
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of a buffer too small for its rows, row indices or destination rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a row index past the destination rows.
    pub fn scatter_rows(
        &self,
        device: &CudaDevice,
        scatter_rows: ScatterRows,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &QuantizationCalibrationLaunch::Scatter(scatter_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`QuantizationCalibrationKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), QuantizationCalibrationKernelsError> {
        self.kernels
            .unload(device)
            .map_err(QuantizationCalibrationKernelsError::KernelsNotUnloaded)
    }

    fn launch_accumulate_running_absolute_maximum_of_rows(
        &self,
        device: &CudaDevice,
        AccumulateRunningAbsoluteMaximumOfRows {
            rows,
            column_count,
            running_maximum,
            ..
        }: AccumulateRunningAbsoluteMaximumOfRows,
        planned: PlannedKernelLaunch<QuantizationCalibrationKernel>,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut running_maximum_pointer = running_maximum.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut running_maximum_pointer).cast(),
            ],
        )
    }

    fn launch_accumulate_upper_triangle_of_column_gram(
        &self,
        device: &CudaDevice,
        AccumulateUpperTriangleOfColumnGram {
            rows,
            row_count,
            column_count,
            gram,
        }: AccumulateUpperTriangleOfColumnGram,
        planned: PlannedKernelLaunch<QuantizationCalibrationKernel>,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut row_count_argument = row_count.get();
        let mut column_count_argument = column_count.get();
        let mut gram_pointer = gram.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut gram_pointer).cast(),
            ],
        )
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<QuantizationCalibrationKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        self.kernels
            .launch(device, planned, kernel_parameters)
            .map_err(QuantizationCalibrationKernelsError::KernelNotRun)
    }

    fn launch_scatter_rows(
        &self,
        device: &CudaDevice,
        ScatterRows {
            rows,
            column_count,
            destination_row_indices,
            destination_rows,
            destination_row_count,
            ..
        }: ScatterRows,
        planned: PlannedKernelLaunch<QuantizationCalibrationKernel>,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut destination_row_indices_pointer = destination_row_indices.device_pointer;
        let mut destination_rows_pointer = destination_rows.device_pointer;
        let mut destination_row_count_argument = destination_row_count.get();

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut destination_row_indices_pointer).cast(),
                (&raw mut destination_rows_pointer).cast(),
                (&raw mut destination_row_count_argument).cast(),
            ],
        )
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &QuantizationCalibrationLaunch,
    ) -> Result<(), QuantizationCalibrationKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(QuantizationCalibrationKernelsError::KernelNotRun)
            })
    }
}
