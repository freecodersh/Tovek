const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_fall_off.luaubc");

#[test]
fn falling_off_and_call_returning_helpers_rebuild() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("= getEquippedAsset()"), "{source}");
    assert!(source.contains("if not verify("), "{source}");
    assert!(source.contains("= getAsset("), "{source}");
}
