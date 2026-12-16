const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_declared_select.luaubc");

#[test]
fn declared_selects_rebuild_their_helper_call() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert_eq!(source.matches("= horizontal(").count(), 3, "{source}");
    assert!(!source.contains("and \"flat\" or"), "{source}");
}
