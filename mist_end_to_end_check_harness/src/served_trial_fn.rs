use std::future::Future;
use std::pin::Pin;

use mist_cuda_catalogued_model_http_server_tests::served_model::ServedModel;

pub type ServedTrialFn =
    for<'served> fn(&'served ServedModel) -> Pin<Box<dyn Future<Output = ()> + Send + 'served>>;
