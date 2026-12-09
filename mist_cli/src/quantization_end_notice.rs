use tokio::sync::Notify;

pub struct QuantizationEndNotice<'notify> {
    pub quantization_ended: &'notify Notify,
}

impl Drop for QuantizationEndNotice<'_> {
    fn drop(&mut self) {
        self.quantization_ended.notify_one();
    }
}
