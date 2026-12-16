use luau_lifter::{DecompileOptions, try_decompile_bytecode_artifact_with_diagnostics};

const BYTECODE: &[u8] = include_bytes!("fixtures/long_elseif_chain.luaubc");

#[test]
fn long_elseif_chain_decompiles_on_the_decompile_stack() {
    let _ = luau_lifter::configure_thread_pool(0);
    let source = luau_lifter::with_decompile_stack(|| {
        try_decompile_bytecode_artifact_with_diagnostics(BYTECODE, 1, None, DecompileOptions::default())
            .map(|artifact| artifact.source)
    })
    .expect("the chain decompiles");
    assert_eq!(source.matches("elseif").count(), 699, "{}", &source[..source.len().min(400)]);
}
