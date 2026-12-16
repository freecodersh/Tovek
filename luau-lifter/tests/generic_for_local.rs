const BYTECODE: &[u8] = include_bytes!("fixtures/generic_for_local.luaubc");

fn decompile() -> String {
    luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles")
}

#[test]
fn iterated_local_drops_protocol_nils() {
    let source = decompile();
    assert!(source.contains(" in clone do"), "{source}");
    assert!(source.contains("callback(), nil, nil do"), "{source}");
    assert_eq!(source.matches(", nil, nil").count(), 1, "{source}");
}

#[test]
fn single_result_call_stays_out_of_the_iterator_slot() {
    let source = decompile();
    assert!(!source.contains(" in callback() do"), "{source}");
    assert_eq!(source.matches("= callback()").count(), 1, "{source}");
}
