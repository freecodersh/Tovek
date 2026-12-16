const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_local_tuple.luaubc");

#[test]
fn helpers_returning_their_locals_rebuild() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("local set, key = makeTrack(CurrentCamera)"), "{source}");
    assert!(source.contains("= makeTrack(p)"), "{source}");
    assert!(source.contains("= makeTrack(instance)"), "{source}");
    assert!(source.contains("local bump, count = counter()"), "{source}");
    assert!(source.contains("local frameClock = FrameClock()"), "{source}");
    assert!(source.contains("print(toNames(children), children)"), "{source}");
}
