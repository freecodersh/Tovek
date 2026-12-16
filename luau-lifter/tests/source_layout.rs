const BYTECODE: &[u8] = include_bytes!("fixtures/source_layout.luaubc");

#[test]
fn output_is_laid_out_as_the_source() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    let expected = include_str!("fixtures/source_layout.luau").replace('\r', "");
    assert_eq!(source.trim_end(), expected.trim_end());
}
