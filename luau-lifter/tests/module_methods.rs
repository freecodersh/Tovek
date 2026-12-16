const BYTECODE: &[u8] = include_bytes!("fixtures/module_methods.luaubc");

#[test]
fn constructor_methods_take_self() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("function Module:RemoteEvent("), "{source}");
    assert!(source.contains("function Module:Connect("), "{source}");
    assert!(source.contains("return self:RemoteEvent("), "{source}");
}
