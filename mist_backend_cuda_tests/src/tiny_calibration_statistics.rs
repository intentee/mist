use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_calibration_statistic_regions::CudaCalibrationStatisticRegions;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_downloaded_statistics::TinyDownloadedStatistics;
use crate::tiny_input_statistics::TinyInputStatistics;

#[derive(Debug)]
pub struct TinyCalibrationStatistics {
    pub token_mixer_input: TinyInputStatistics,
    pub token_mixer_output_projection_input: TinyInputStatistics,
    pub gate_and_up_projection_input: TinyInputStatistics,
    pub down_projection_input: TinyInputStatistics,
    pub key_absolute_maximum: CudaDeviceAllocation,
    pub value_absolute_maximum: CudaDeviceAllocation,
}

impl TinyCalibrationStatistics {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of statistics the device cannot allocate or zero.
    pub fn zeroed(
        device: &CudaDevice,
        hidden_width: NonZeroU32,
        token_mixer_output_projection_input_width: NonZeroU32,
        intermediate_width: NonZeroU32,
    ) -> Result<Self, CudaBackendTestsError> {
        Ok(Self {
            token_mixer_input: TinyInputStatistics::zeroed(device, hidden_width)?,
            token_mixer_output_projection_input: TinyInputStatistics::zeroed(
                device,
                token_mixer_output_projection_input_width,
            )?,
            gate_and_up_projection_input: TinyInputStatistics::zeroed(device, hidden_width)?,
            down_projection_input: TinyInputStatistics::zeroed(device, intermediate_width)?,
            key_absolute_maximum: TinyInputStatistics::zeroed_allocation(device, size_of::<f32>())?,
            value_absolute_maximum: TinyInputStatistics::zeroed_allocation(
                device,
                size_of::<f32>(),
            )?,
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendTestsError::StatisticsNotRead`] when the device cannot read a statistic.
    pub fn downloaded(
        &self,
        device: &CudaDevice,
    ) -> Result<TinyDownloadedStatistics, CudaBackendTestsError> {
        let download = |allocations: &[&CudaDeviceAllocation]| {
            allocations
                .iter()
                .map(|allocation| {
                    let mut bytes = vec![0_u8; allocation.byte_count];

                    device
                        .copy_from_device(allocation, 0, &mut bytes)
                        .map(|()| bytes)
                        .map_err(CudaBackendTestsError::StatisticsNotRead)
                })
                .collect::<Result<Vec<Vec<u8>>, CudaBackendTestsError>>()
        };

        download(&[
            &self.token_mixer_input.gram,
            &self.token_mixer_output_projection_input.gram,
            &self.gate_and_up_projection_input.gram,
            &self.down_projection_input.gram,
        ])
        .and_then(|input_grams| {
            download(&[
                &self.token_mixer_input.absolute_maximum,
                &self.token_mixer_output_projection_input.absolute_maximum,
                &self.gate_and_up_projection_input.absolute_maximum,
                &self.down_projection_input.absolute_maximum,
                &self.key_absolute_maximum,
                &self.value_absolute_maximum,
            ])
            .map(
                |input_key_and_value_absolute_maxima| TinyDownloadedStatistics {
                    input_grams,
                    input_key_and_value_absolute_maxima,
                },
            )
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendTestsError::StatisticsNotFreed`] when the device cannot free a statistic.
    pub fn freed(self, device: &CudaDevice) -> Result<(), CudaBackendTestsError> {
        [
            self.token_mixer_input.gram,
            self.token_mixer_input.absolute_maximum,
            self.token_mixer_output_projection_input.gram,
            self.token_mixer_output_projection_input.absolute_maximum,
            self.gate_and_up_projection_input.gram,
            self.gate_and_up_projection_input.absolute_maximum,
            self.down_projection_input.gram,
            self.down_projection_input.absolute_maximum,
            self.key_absolute_maximum,
            self.value_absolute_maximum,
        ]
        .into_iter()
        .try_for_each(|allocation| {
            device
                .free_memory(allocation)
                .map_err(CudaBackendTestsError::StatisticsNotFreed)
        })
    }

    #[must_use]
    pub fn regions(&self) -> CudaCalibrationStatisticRegions {
        CudaCalibrationStatisticRegions {
            token_mixer_input: self.token_mixer_input.regions(),
            token_mixer_output_projection_input: self.token_mixer_output_projection_input.regions(),
            gate_and_up_projection_input: self.gate_and_up_projection_input.regions(),
            down_projection_input: self.down_projection_input.regions(),
            key_absolute_maximum: *self.key_absolute_maximum,
            value_absolute_maximum: *self.value_absolute_maximum,
        }
    }
}
