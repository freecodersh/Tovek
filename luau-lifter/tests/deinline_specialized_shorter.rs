const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_specialized_shorter.luaubc");

#[test]
fn a_copy_shortened_by_a_constant_argument_rebuilds() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("helper(false)"), "{source}");
    assert!(source.contains("helper(true)"), "{source}");
    assert!(source.contains("leading(false)"), "{source}");
    assert!(source.contains("leading(true)"), "{source}");
}
