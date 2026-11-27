use mist_engine_thread_tests::tiny_engine_thread::tiny_engine_thread;

#[tokio::test]
async fn occupancy_is_reported_while_serving() {
    assert_eq!(
        tiny_engine_thread()
            .unwrap()
            .client()
            .occupancy()
            .await
            .unwrap()
            .kv_memory
            .unreserved_state_slots,
        2
    );
}
