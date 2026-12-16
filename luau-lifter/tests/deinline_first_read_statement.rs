const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_first_read_statement.luaubc");

#[test]
fn statement_helpers_take_a_first_read_argument() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("return sCurve(toCurveSpace(math.abs("), "{source}");
    assert!(source.contains("syncTo(total) --"), "{source}");
    assert!(source.contains("keep(Vector2.new("), "{source}");
}
