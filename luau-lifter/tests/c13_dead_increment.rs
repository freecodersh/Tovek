const BYTECODE: &[u8] = include_bytes!("fixtures/dead_self_update.luaubc");

#[test]
fn dead_self_update_stays_a_compound_increment() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(!source.contains("local _ ="), "a dead increment became a throwaway local:\n{source}");
    assert_eq!(source.matches("+= 1").count(), 3, "{source}");
}
