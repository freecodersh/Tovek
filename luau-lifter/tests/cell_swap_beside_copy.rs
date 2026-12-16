const BYTECODE: &[u8] = include_bytes!("fixtures/cell_swap_beside_copy.luaubc");

#[test]
fn cell_swap_keeps_both_variables() {
    let source = luau_lifter::try_decompile_bytecode_with_options(BYTECODE, 1, None, Default::default())
        .expect("fixture decompiles");
    let self_assignment = source.lines().map(str::trim).find(|line| {
        line.split_once(" = ").is_some_and(|(left, right)| left == right && !left.contains(' '))
    });
    assert!(self_assignment.is_none(), "{source}");
}
