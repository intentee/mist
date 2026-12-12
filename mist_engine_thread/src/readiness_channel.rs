use tokio::sync::watch;

use mist_engine_client::engine_readiness::EngineReadiness;

pub struct ReadinessChannel {
    sender: watch::Sender<EngineReadiness>,
}

impl ReadinessChannel {
    pub const fn new(sender: watch::Sender<EngineReadiness>) -> Self {
        Self { sender }
    }

    pub fn mark_ready(&self) {
        self.sender.send_replace(EngineReadiness::Ready);
    }
}

impl Drop for ReadinessChannel {
    fn drop(&mut self) {
        self.sender.send_replace(EngineReadiness::Stopped);
    }
}
