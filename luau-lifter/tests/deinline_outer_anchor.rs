const BYTECODE: &[u8] = include_bytes!("fixtures/deinline_outer_anchor.luaubc");

#[test]
fn outer_locals_anchor_helpers_and_the_longest_match_wins() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(source.contains("emit(instance.Smoke)"), "{source}");
    assert!(source.contains(":FindFirstChild(\"Beams\"))"), "{source}");
    assert!(source.contains("purchase(nil)"), "{source}");
}
