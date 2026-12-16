const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_kept_copies.luaubc");

#[test]
fn copies_a_call_does_not_stand_for_stay() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("the open constructor is no argument");
    assert!(!source.contains("= bindk("), "{source}");
    assert!(!source.contains("\nlocal function fn"), "{source}");
    assert!(source.contains("\"shadow:\" .. i"), "{source}");
}
