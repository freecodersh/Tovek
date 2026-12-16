const BYTECODE: &[u8] = include_bytes!("fixtures/loop_return_skips_loop_tail.luaubc");

#[test]
fn loop_return_past_a_branching_tail_structures_under_a_flag() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    assert!(!source.contains("goto"), "{source}");
    assert!(source.contains("flag = false"), "{source}");
}
