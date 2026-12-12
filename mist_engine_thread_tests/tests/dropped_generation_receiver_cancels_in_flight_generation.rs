use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::pin;
use std::task::Context;
use std::task::Waker;

use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn dropped_generation_receiver_cancels_in_flight_generation() {
    let engine_thread = tiny_engine_thread().unwrap();
    let engine_client = engine_thread.client();
    {
        let mut cancelled_before_dequeue = pin!(engine_client.submit_generation(
            greedy_generation_request(vec![1], NonZeroUsize::new(3).unwrap())
        ));
        let mut context = Context::from_waker(Waker::noop());
        assert!(
            cancelled_before_dequeue
                .as_mut()
                .poll(&mut context)
                .is_pending()
        );
    }

    let first = engine_client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(3).unwrap(),
        ))
        .await
        .unwrap();
    let second = engine_client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(3).unwrap(),
        ))
        .await
        .unwrap();
    let third = engine_client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(3).unwrap(),
        ))
        .await
        .unwrap();

    drop(third);
    drop(first);
    drop(second);

    let occupancy = engine_client.occupancy().await.unwrap();

    assert_eq!(
        [occupancy.admitted_generations, occupancy.queued_requests],
        [0, 0]
    );
    engine_thread.shutdown().unwrap();
}
