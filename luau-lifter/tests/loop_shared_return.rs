const EVENTS: &[u8] = include_bytes!("fixtures/events_shared_return.luaubc");
const LOOPS: &[u8] = include_bytes!("fixtures/loop_shared_return.luaubc");

#[test]
fn events_shared_loop_return_is_source_shaped() {
    let source = luau_lifter::try_decompile_bytecode_with_options(
        EVENTS, 203, Some("Events"), Default::default(),
    ).expect("Events decompiles without a synthetic dispatcher");
    for marker in ["goto ", "::", "controlFlowState", "GenericFor", "NumFor"] {
        assert!(!source.contains(marker), "{marker}:\n{source}");
    }
    assert!(source.contains("sendEventsInArray("), "{source}");
    assert!(source.contains("for ") && source.contains(" in pairs("), "{source}");
    assert_eq!(source.matches("getClientTsAdjusted(").count(), 3,
        "the existing definition and both reconstructed timestamp calls:\n{source}");
}

#[test]
fn shared_returns_in_loop_variants_are_source_shaped() {
    let source = luau_lifter::try_decompile_bytecode_with_options(
        LOOPS, 1, None, Default::default(),
    ).expect("shared returns in generic/numeric/while/repeat and nested/sequential loops");
    for marker in ["goto ", "controlFlowState", "GenericFor", "NumFor"] {
        assert!(!source.contains(marker), "{marker}:\n{source}");
    }
 }
