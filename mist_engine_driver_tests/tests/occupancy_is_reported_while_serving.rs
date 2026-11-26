use mist_engine_driver_tests::tiny_engine_driver::tiny_engine_driver;

#[tokio::test]
async fn occupancy_is_reported_while_serving() {
    assert_eq!(
        tiny_engine_driver()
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
