use std::future::Future;
use std::pin::Pin;

use crate::mist_serve_process::MistServeProcess;

pub type MistServeProcessTrialFn = fn(MistServeProcess) -> Pin<Box<dyn Future<Output = ()> + Send>>;
