const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_declared_prefix.luaubc");

#[test]
fn declared_selects_after_a_prefix_rebuild_their_helper_call() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert_eq!(source.matches("= clampDepthValue(").count(), 2, "{source}");
    assert!(source.contains(":SetAttribute(\"ChainDepthLimit\", clampDepthValue("), "{source}");
}
