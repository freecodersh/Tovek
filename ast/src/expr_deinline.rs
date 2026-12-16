//! Expression-level de-inliner (proposal §7): reverses Luau `-O2` inlining of a
//! small pure scalar helper whose body was copied into a caller as a
//! *sub-expression* of a larger condition / RValue — the case the
//! statement-region [`crate::deinline`] pass cannot see.
//!
//! Flagship (`DecompiledTest/Client/ChatTipsClient.luau`):
//!
//! ```luau
//! local function isFiniteNumber(p)
//!     return if typeof(p) == "number" and (p == p and p > -math.huge) then p < math.huge else false
//! end
//!
//! -- caller, with isFiniteNumber inlined as an expression under `not (...)`:
//! local v4 = not (if typeof(v2) == "number" and (v2 == v2 and v2 > -math.huge) then v2 < math.huge else false)
//!     and 240 or math.clamp(math.floor(v2 + 0.5), 5, 86400)
//! ```
//!
//! becomes
//!
//! ```luau
//! local v4 = not isFiniteNumber(v2) and 240 or math.clamp(math.floor(v2 + 0.5), 5, 86400)
//! ```
//!
//! # Where this runs, and why it matters
//!
//! This pass MUST run AFTER `reconstruct_conditional_expressions` (so
//! `IfExpression`/`and`/`or` exist) but BEFORE `normalize_conditions`. The latter
//! pushes `not` inward by De Morgan: the call-site copy above, sitting under
//! `not (...)`, would be rewritten into a disjunction
//! (`typeof(v2) ~= "number" or ... or not (v2 < math.huge)`) while the standalone
//! helper body collapses to a conjunction — two structurally unrelated trees an
//! EXACT unifier can never bridge. Run *before* normalization and both the helper
//! body `E` and the embedded copy are the same freshly-reconstructed tree; the
//! `not (...)` wrapper is preserved verbatim by the in-place rewrite, and the
//! later `normalize_conditions` keeps `not isFiniteNumber(v2)` (it cannot De Morgan
//! a call). See `luau-lifter/src/lib.rs`.
//!
//! # Why it is correct (refuse-by-default, like [`crate::deinline`])
//!
//! Replacing an in-place sub-expression `S = E[params := args]` with
//! `helper(args)` is observationally equivalent in Luau when:
//!
//!   * **In place** — the call occupies `S`'s exact evaluation slot, so the
//!     enclosing short-circuit / conditionality (`and`/`or`/`if-expr`) and the
//!     body's own internal short-circuits + side effects are reproduced
//!     identically (guaranteed by the exact structural match). Body purity is NOT
//!     required: `typeof(p)` is a side-effecting call yet is fine, because the
//!     body's effects happen identically either way.
//!   * **Single scalar result** — the helper returns exactly one scalar on every
//!     path (`is_scalar_return_value` on `E`'s root), so `helper(args)` yields one
//!     value in ANY expression slot, including a multi-value tail position.
//!   * **Arg hoist-safety** — `helper(args)` evaluates each argument once, eagerly,
//!     left-to-right, whereas `S` evaluates each parameter occurrence lazily at its
//!     position. The only semantic delta is therefore arg-evaluation timing/count;
//!     it vanishes iff every bound argument is **side-effect-free** (so an arg that
//!     `E` never evaluates on some path, or evaluates several times, is neutral)
//!     AND **value-stable** (reads no local written inside `S` — provably vacuous
//!     here, since an eligible `E` is a closure-free RValue with no statement
//!     writes, but kept as belt-and-suspenders).
//!
//! Everything is matched by the same exact unifier the statement pass uses
//! ([`crate::deinline::unify_rvalue`]): parameters are bind-once holes, callee
//! locals an injective renaming, and globals/literals(NaN-bit-exact)/operators/
//! upvalues must match exactly — NO commutativity, associativity, or De-Morgan.
//!
//! The additional [`arithmetic`] family accepts named bytecode helpers without
//! global/string anchors. It constructs an internal return/selection pattern,
//! admits only parameter/literal arithmetic, checks reference-capture stability,
//! and uses deterministic search budgets. Its separate output marker identifies
//! equivalent-call inference; it does not assert unique original call sites.

use std::mem::Discriminant;

pub(crate) mod arithmetic;

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use triomphe::Arc;

use crate::deinline::{
    Bindings, MatchCtx, anchors_in_rvalue, body_unsafe, canon,
    is_scalar_return_value, visit_stmt_rvalues, visit_stmt_rvalues_mut, unify_rvalue,
};
use crate::{Block, Call, Function, LValue, LocalRw, RValue, RcLocal, Select, Statement, Traverse};

type FnPtr = *const Mutex<Function>;

const ANCHOR_FLOOR: usize = 2;
/// `E` must have at least this many RValue nodes — a second readability floor that
/// rejects single-operator helpers the anchor gate might admit.
pub(crate) const NODE_COUNT_FLOOR: usize = 5;
/// A site is only rewritten when the inlined subtree `S` is at least this many
/// nodes larger than its replacement `helper(args)` — so `f(bigExpr)` non-shrinks
/// are refused.
pub(crate) const NET_SAVING_FLOOR: usize = 4;

struct ExprTarget {
    f_local: RcLocal,
    func_ptr: FnPtr,
    expr: RValue,
    params: FxHashSet<RcLocal>,
    locals: FxHashSet<RcLocal>,
    param_order: Vec<RcLocal>,
    arithmetic: Option<std::rc::Rc<arithmetic::AttemptBudget>>,
    leading: crate::evaluation_order::LeadingReads,
    free_cells: Vec<RcLocal>,
    upvalues: std::rc::Rc<FunctionUpvalues>,
    captures: std::rc::Rc<crate::deinline_safety::CaptureSafety>,
    search: std::rc::Rc<crate::deinline_safety::SearchBudget>,
    protect_definition: bool,
    evidence: bool,
    proto: Option<usize>,
    own_lines: crate::source_lines::SourceLines,
}

impl ExprTarget {
    fn ctx<'a>(&'a self, fold: &'a crate::deinline::fold::PureHelpers) -> MatchCtx<'a> {
        MatchCtx {
            params: &self.params,
            locals: &self.locals,
            captures: None,
            fold: Some(fold),
            statement: false,
        }
    }
}

pub fn expr_deinline(body: &mut Block) { run(body, false); }

/// Match named scalar helpers before cleanup can consume their only binding
/// into an export property. A committed call keeps that lexical binder alive.
pub fn arithmetic_deinline_early(body: &mut Block) { run(body, true); }

fn run(body: &mut Block, arithmetic_only: bool) {
    let copies = crate::deinline::evidence::current();
    if copies.as_ref().is_some_and(|copies| copies.shows_none()) && !crate::deinline::recorded() {
        return;
    }
    let _functions = crate::functions::Chunk::unless_known(body);
    let shown = copies.as_ref().and_then(|copies| crate::deinline::shown_helpers(body, &[], copies));
    let mut targets = collect_expr_targets(body, arithmetic_only, copies.as_deref(), shown.as_ref());
    if arithmetic_only {
        targets.retain(|t| t.arithmetic.is_some());
        for target in &mut targets { target.protect_definition = true; }
    }
    if targets.first().is_none_or(|target| {
        target.captures.dynamic_environment() || target.captures.call_frames_untracked()
    }) {
        return;
    }
    let mut decl_map: FxHashMap<RcLocal, std::ops::Range<usize>> = FxHashMap::default();
    for (i, t) in targets.iter().enumerate() {
        decl_map.entry(t.f_local.clone()).and_modify(|range| range.end = i + 1).or_insert(i..i + 1);
    }
    let mut by_root: FxHashMap<Discriminant<RValue>, Vec<usize>> = FxHashMap::default();
    for (i, t) in targets.iter().enumerate() {
        by_root
            .entry(std::mem::discriminant(&t.expr))
            .or_default()
            .push(i);
        if t.arithmetic.is_some() && matches!(t.expr, RValue::IfExpression(_)) {
            by_root
                .entry(std::mem::discriminant(&RValue::Binary(crate::Binary::new(
                    crate::Literal::Nil.into(),
                    crate::Literal::Nil.into(),
                    crate::BinaryOperation::Or,
                ))))
                .or_default()
                .push(i);
        }
    }
    let mut walk = Walk {
        targets: &targets,
        by_root: &by_root,
        decl_map: &decl_map,
        round: Round::Normal,
        copies: copies.clone(),
        protos: FxHashMap::default(),
        probed: FxHashMap::default(),
        rebuilt: FxHashMap::default(),
        twinned: targets.iter().filter(|t| t.evidence).map(|t| t.f_local.clone()).collect(),
        loud: None,
    };
    walk.loud = crate::functions::unshared(body).then(|| crate::functions::marked_functions(body, |function| {
        let pointer = function.map(|(handle, function)| {
            let pointer = Arc::as_ptr(&handle.0);
            walk.protos.insert(pointer, function.bytecode_proto_id);
            pointer
        });
        (0..targets.len()).any(|idx| !walk.absent(idx, pointer))
    }));
    if walk.loud.as_ref().is_some_and(crate::functions::Marked::is_empty) {
        return;
    }
    let _sharing = crate::literal_sharing::enter(body, &[], &Default::default());
    walk_block(&mut body.0, &mut walk, &[], None);
    if copies.is_none() || !targets.iter().any(|t| t.evidence) {
        return;
    }
    let mut rebuilt: FxHashSet<RcLocal> = FxHashSet::default();
    for _ in 0..4 {
        walk.round = Round::Probe;
        walk.probed.clear();
        walk.rebuilt.clear();
        walk_block(&mut body.0, &mut walk, &[], None);
        let admitted = walk.admitted();
        if admitted.is_empty() {
            break;
        }
        walk.round = Round::Admit(admitted);
        walk.probed.clear();
        walk_block(&mut body.0, &mut walk, &[], None);
        if walk.probed.is_empty() {
            break;
        }
        rebuilt.extend(walk.probed.keys().map(|(_, binder)| binder.clone()));
    }
    if !rebuilt.is_empty() {
        fold_literal_arguments(&mut body.0, &rebuilt);
    }
}

fn fold_literal_arguments(stmts: &mut Vec<Statement>, binders: &FxHashSet<RcLocal>) {
    fn fill(value: &mut RValue, local: &RcLocal, literal: &RValue, binders: &FxHashSet<RcLocal>) -> bool {
        if let RValue::Call(call) | RValue::Select(crate::Select::Call(call)) = value
            && call.rebuilt.is_some()
            && matches!(call.value.as_ref(), RValue::Local(callee) if binders.contains(callee))
            && let Some(argument) = call.arguments.iter_mut().find(|argument| matches!(argument, RValue::Local(read) if read == local))
        {
            *argument = literal.clone();
            return true;
        }
        if matches!(value, RValue::Closure(_)) {
            return false;
        }
        let mut done = false;
        value.visit_rvalues_mut(&mut |child| {
            done = fill(child, local, literal, binders);
            !done
        });
        done
    }
    for statement in stmts.iter_mut() {
        match statement {
            Statement::If(branch) => {
                fold_literal_arguments(&mut branch.then_block.lock().0, binders);
                fold_literal_arguments(&mut branch.else_block.lock().0, binders);
            }
            Statement::While(node) => fold_literal_arguments(&mut node.block.lock().0, binders),
            Statement::Repeat(node) => fold_literal_arguments(&mut node.block.lock().0, binders),
            Statement::NumericFor(node) => fold_literal_arguments(&mut node.block.lock().0, binders),
            Statement::GenericFor(node) => fold_literal_arguments(&mut node.block.lock().0, binders),
            _ => {}
        }
        visit_stmt_rvalues_mut(statement, &mut |value| {
            fold_in_closures(value, binders);
            true
        });
    }
    fn fold_in_closures(value: &mut RValue, binders: &FxHashSet<RcLocal>) {
        if let RValue::Closure(closure) = value {
            fold_literal_arguments(&mut closure.function.0.lock().body.0, binders);
            return;
        }
        value.visit_rvalues_mut(&mut |child| {
            fold_in_closures(child, binders);
            true
        });
    }
    let mut index = 1;
    while index < stmts.len() {
        let declared = match &stmts[index - 1] {
            Statement::Assign(assign)
                if assign.prefix && !assign.parallel && assign.left.len() == 1 && assign.right.len() == 1 =>
            {
                match (&assign.left[0], &assign.right[0]) {
                    (LValue::Local(local), RValue::Literal(_)) if !local.preserve_binding() => {
                        Some((local.clone(), assign.right[0].clone()))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        let folds = declared.as_ref().is_some_and(|(local, _)| {
            let mut written = FxHashSet::default();
            crate::deinline::collect_written(&stmts[index..], &mut written);
            !written.contains(local) && crate::deinline::count_local_reads(&stmts[index..], local) == 1
        });
        if folds
            && let Some((local, literal)) = declared
            && {
                let mut filled = false;
                visit_stmt_rvalues_mut(&mut stmts[index], &mut |value| {
                    filled = fill(value, &local, &literal, binders);
                    !filled
                });
                filled
            }
        {
            stmts.remove(index - 1);
            index = index.saturating_sub(1).max(1);
            continue;
        }
        index += 1;
    }
}

enum Round {
    Normal,
    Probe,
    Admit(FxHashSet<(Option<FnPtr>, RcLocal)>),
}

struct Walk<'a> {
    targets: &'a [ExprTarget],
    by_root: &'a FxHashMap<Discriminant<RValue>, Vec<usize>>,
    decl_map: &'a FxHashMap<RcLocal, std::ops::Range<usize>>,
    round: Round,
    copies: Option<std::rc::Rc<crate::deinline::evidence::Copies>>,
    protos: FxHashMap<FnPtr, Option<usize>>,
    probed: FxHashMap<(Option<FnPtr>, RcLocal), (usize, Option<usize>, bool)>,
    rebuilt: FxHashMap<(Option<FnPtr>, RcLocal), usize>,
    twinned: FxHashSet<RcLocal>,
    loud: Option<crate::functions::Marked>,
}

impl Walk<'_> {
    fn caller(&self, function: Option<FnPtr>) -> Option<usize> {
        match function {
            None => self.copies.as_ref().map(|copies| copies.main),
            Some(function) => self.protos.get(&function).copied().flatten(),
        }
    }

    fn copies_in(&self, function: Option<FnPtr>, t: &ExprTarget) -> u32 {
        match (&self.copies, self.caller(function), t.proto) {
            (Some(copies), Some(caller), Some(helper)) => copies.copies(Some(caller), helper),
            _ => 0,
        }
    }

    fn absent(&self, idx: usize, function: Option<FnPtr>) -> bool {
        matches!((&self.copies, self.caller(function), self.targets[idx].proto),
            (Some(copies), Some(caller), Some(helper)) if !copies.present(Some(caller), helper))
    }

    fn role(&self, idx: usize, function: Option<FnPtr>) -> (bool, bool) {
        let t = &self.targets[idx];
        if self.absent(idx, function) {
            return (false, false);
        }
        match &self.round {
            Round::Normal => (!t.evidence, !t.evidence),
            Round::Probe => {
                let tried = if t.evidence { self.copies_in(function, t) > 0 } else { !self.twinned.contains(&t.f_local) };
                (t.evidence && tried, tried)
            }
            Round::Admit(admitted) => {
                let admit = t.evidence && admitted.contains(&(function, t.f_local.clone()));
                let tried = admit
                    || if t.evidence { self.copies_in(function, t) > 0 } else { !self.twinned.contains(&t.f_local) };
                (admit, tried)
            }
        }
    }

    fn admitted(&self) -> FxHashSet<(Option<FnPtr>, RcLocal)> {
        let Some(copies) = &self.copies else { return FxHashSet::default() };
        let pairs: Vec<_> = self.probed.iter().collect();
        let counts: Vec<_> = pairs
            .iter()
            .map(|&(key, &(hits, proto, by_lines))| {
                let caller = self.caller(key.0);
                crate::deinline::evidence::Probed {
                    caller,
                    helper: proto,
                    hits,
                    rebuilt: self.rebuilt.get(key).copied().unwrap_or(0),
                    folded_left: proto.map_or(0, |helper| crate::deinline::evidence::folded_left(copies, caller, helper)),
                    by_lines,
                }
            })
            .collect();
        let admit = crate::deinline::evidence::admitted(copies, &counts);
        if crate::env_flag!("MEDAL_TRACE_EVIDENCE") {
            for ((key, _), (count, admit)) in pairs.iter().zip(counts.iter().zip(&admit)) {
                eprintln!(
                    "EVIDENCE expression caller=p{:?} helper={} proto=p{:?} hits={} rebuilt={} folded_left={} admit={admit}",
                    count.caller, key.1, count.helper, count.hits, count.rebuilt, count.folded_left
                );
            }
        }
        pairs.into_iter().zip(admit).filter(|(_, admit)| *admit).map(|((key, _), _)| key.clone()).collect()
    }
}

struct HelperCandidate {
    f_local: RcLocal,
    func_ptr: FnPtr,
    expr: RValue,
    parameters: Vec<RcLocal>,
    prototype: Option<usize>,
    own_lines: crate::source_lines::SourceLines,
    arithmetic: bool,
    function: Arc<Mutex<Function>>,
    evidence: bool,
}

fn helper_candidates(
    declared: &[(RcLocal, Arc<Mutex<Function>>)],
    arithmetic_only: bool,
    copies: Option<&crate::deinline::evidence::Copies>,
) -> Vec<HelperCandidate> {
    let mut candidates = Vec::new();
    declared.iter().for_each(|(l, fa)| {
        let g = fa.lock();
        if g.is_variadic || body_unsafe(&g.body.0) {
            return;
        }
        let candidate = |expr: RValue, arithmetic, evidence| HelperCandidate {
            f_local: l.clone(),
            func_ptr: Arc::as_ptr(fa),
            expr,
            parameters: g.parameters.clone(),
            prototype: g.bytecode_proto_id,
            own_lines: g.source_lines,
            arithmetic,
            function: fa.clone(),
            evidence,
        };
        let inlined = g.bytecode_proto_id.is_some_and(|proto| copies.is_some_and(|copies| copies.inlined_anywhere(proto)));
        if let Some(expr) = arithmetic::pattern(&g) {
            if inlined {
                candidates.push(candidate(expr.clone(), true, false));
                candidates.push(candidate(expr, true, true));
            } else {
                candidates.push(candidate(expr, true, false));
            }
            return;
        }
        if arithmetic_only {
            return;
        }
        if !may_be_one_return(&g.body) {
            return;
        }
        let shape = crate::deinline_safety::CaptureSafety::new(&g.body);
        if !shape.complete() || shape.nodes() > 2048 { return; }
        let pat = canon(&g.body.0);
        let expr = match pat.as_slice() {
            [Statement::Return(r)] if r.values.len() == 1 => r.values[0].clone(),
            _ => return,
        };
        if !is_scalar_return_value(&expr) {
            let call_root = matches!(
                expr,
                RValue::Call(_) | RValue::MethodCall(_) | RValue::Select(Select::Call(_) | Select::MethodCall(_))
            );
            if call_root && inlined && !expr.any_local_read(&mut |rl| rl == l) {
                candidates.push(candidate(expr, false, true));
            }
            return;
        }
        if expr.any_local_read(&mut |rl| rl == l) {
            return;
        }
        let mut anchors = 0usize;
        anchors_in_rvalue(&expr, &mut anchors);
        if anchors < ANCHOR_FLOOR || node_count(&expr) < NODE_COUNT_FLOOR {
            if inlined && node_count(&expr) >= 2 {
                candidates.push(candidate(expr, false, true));
            }
            return;
        }
        if inlined {
            candidates.push(candidate(expr.clone(), false, false));
            candidates.push(candidate(expr, false, true));
        } else {
            candidates.push(candidate(expr, false, false));
        }
    });
    candidates
}

fn may_be_one_return(body: &Block) -> bool {
    let first = body.0.iter().find(|statement| !matches!(statement, Statement::Comment(_) | Statement::Empty(_)));
    matches!(first, Some(Statement::If(_) | Statement::Return(_)))
        && !body.any_statement(&mut |statement| match statement {
            Statement::If(_) | Statement::Return(_) | Statement::Comment(_) | Statement::Empty(_) => false,
            Statement::Assign(assign) => assign.left.iter().any(|left| left.as_local().is_none()),
            _ => true,
        })
}

fn collect_expr_targets(
    body: &Block,
    arithmetic_only: bool,
    copies: Option<&crate::deinline::evidence::Copies>,
    shown: Option<&FxHashSet<usize>>,
) -> Vec<ExprTarget> {
    let recording = crate::call_origins::active();
    let mut declared = Vec::new();
    crate::functions::each_declared(body, |binder, function| declared.push((binder.clone(), function.clone())));
    let is_shown = |proto: Option<usize>| shown.is_none_or(|shown| proto.is_some_and(|proto| shown.contains(&proto)));
    if !declared.iter().any(|(_, function)| is_shown(function.lock().bytecode_proto_id))
        || arithmetic_only && !recording && !helper_candidates(&declared, true, None).iter().any(|candidate| is_shown(candidate.prototype))
    {
        return Vec::new();
    }
    let mut candidates = helper_candidates(&declared, false, copies);
    if !candidates.iter().any(|candidate| is_shown(candidate.prototype))
        || !crate::deinline::recorded() && !any_unifies(body, &candidates, arithmetic_only, copies)
    {
        return Vec::new();
    }
    let write_counts = chunk_write_counts(body);
    candidates.retain(|candidate| write_counts.get(&candidate.f_local) == Some(&1));
    if candidates.is_empty() {
        return Vec::new();
    }
    let captures = std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(body));
    if !captures.complete() { return Vec::new(); }
    let upvalues = std::rc::Rc::new(function_upvalues(body));
    let search = std::rc::Rc::new(crate::deinline_safety::SearchBudget::default());
    let arithmetic_budget = std::rc::Rc::new(arithmetic::AttemptBudget::default());
    let mut arithmetic_targets = 0usize;
    let mut targets = Vec::new();
    for candidate in candidates {
        if !captures.copies_unchanged(candidate.func_ptr as usize)
            || captures.value_reads_frames(&candidate.expr)
        {
            continue;
        }
        if candidate.arithmetic && !candidate.evidence {
            arithmetic_targets += 1;
            if arithmetic_targets > arithmetic::MAX_TARGETS {
                continue;
            }
        }
        crate::call_origins::register_callee(candidate.f_local.stable_id(), candidate.prototype);
        let leading = leading_reads(&candidate.function.lock().body.0, &candidate.parameters, &captures);
        let mut free_cells = Vec::new();
        candidate.expr.visit_local_reads(&mut |local| {
            if !candidate.parameters.contains(local) && captures.closure_written(local) && !free_cells.contains(local) {
                free_cells.push(local.clone());
            }
            true
        });
        targets.push(ExprTarget {
            params: candidate.parameters.iter().cloned().collect(),
            f_local: candidate.f_local,
            func_ptr: candidate.func_ptr,
            expr: candidate.expr,
            locals: FxHashSet::default(),
            param_order: candidate.parameters,
            arithmetic: candidate.arithmetic.then(|| arithmetic_budget.clone()),
            leading,
            free_cells,
            upvalues: upvalues.clone(),
            captures: captures.clone(),
            search: search.clone(),
            protect_definition: candidate.arithmetic,
            evidence: candidate.evidence,
            proto: candidate.prototype,
            own_lines: candidate.own_lines,
        });
    }
    if targets.iter().filter(|t| !t.evidence).count() > 256 { return Vec::new(); }
    if targets.iter().filter(|t| t.evidence).count() > 256
        || targets.iter().filter(|t| t.evidence && t.arithmetic.is_some()).count() > arithmetic::MAX_TARGETS
    {
        targets.retain(|t| !t.evidence);
    }
    if arithmetic_targets > arithmetic::MAX_TARGETS {
        targets.retain(|t| t.arithmetic.is_none());
    }
    targets
}
fn any_unifies(
    body: &Block,
    candidates: &[HelperCandidate],
    arithmetic_only: bool,
    copies: Option<&crate::deinline::evidence::Copies>,
) -> bool {
    struct Pattern<'a> {
        candidate: &'a HelperCandidate,
        params: FxHashSet<RcLocal>,
    }
    impl Pattern<'_> {
        fn unifies(&self, value: &RValue) -> bool {
            let (fold, locals) = (crate::deinline::fold::PureHelpers::default(), FxHashSet::default());
            let ctx = MatchCtx { params: &self.params, locals: &locals, captures: None, fold: Some(&fold), statement: false };
            let expr = &self.candidate.expr;
            let mut b = Bindings::default();
            if self.candidate.arithmetic {
                arithmetic::unify(&ctx, expr, value, &mut b)
            } else {
                std::mem::discriminant(expr) == std::mem::discriminant(value) && unify_rvalue(&ctx, expr, value, &mut b).is_ok()
            }
        }
    }
    fn regions(stmts: &[Statement], patterns: &[&Pattern]) -> bool {
        let arithmetic = |stmts: &[Statement]| {
            arithmetic::region_under(stmts, None)
                .is_some_and(|value| patterns.iter().any(|pattern| pattern.candidate.arithmetic && pattern.unifies(&value)))
        };
        (0..stmts.len()).any(|index| {
            let rest = &stmts[index..];
            if arithmetic(rest) {
                return true;
            }
            let [Statement::Assign(decl), Statement::If(_), ..] = rest else { return false };
            let [LValue::Local(result)] = decl.left.as_slice() else { return false };
            decl.prefix && !decl.parallel
                && arithmetic(&[rest[0].clone(), rest[1].clone(), crate::Return::new(vec![result.clone().into()]).into()])
        }) || stmts.iter().any(|statement| {
            let mut found = false;
            crate::functions::child_blocks(statement, &mut |child| found = found || regions(&child.0, patterns));
            found
        })
    }
    let patterns: Vec<Pattern> = candidates.iter().enumerate()
        .filter(|&(index, candidate)| index == 0 || candidates[index - 1].func_ptr != candidate.func_ptr)
        .filter(|(_, candidate)| candidate.arithmetic || !arithmetic_only)
        .map(|(_, candidate)| Pattern { candidate, params: candidate.parameters.iter().cloned().collect() })
        .collect();
    let in_body = |caller: Option<usize>, body: &Block| {
        let here: Vec<&Pattern> = patterns.iter()
            .filter(|pattern| !matches!((copies, caller, pattern.candidate.prototype),
                (Some(copies), Some(caller), Some(helper)) if !copies.present(Some(caller), helper)))
            .collect();
        if here.is_empty() {
            return false;
        }
        let mut found = false;
        body.any_statement(&mut |statement| {
            crate::functions::values(statement, &mut |value| {
                found = found || here.iter().any(|pattern| pattern.unifies(value))
                    || turned_comparison(value).is_some_and(|turned| here.iter().any(|pattern| pattern.unifies(&turned)));
            });
            found
        }) || here.iter().any(|pattern| pattern.candidate.arithmetic) && regions(&body.0, &here)
    };
    in_body(copies.map(|copies| copies.main), body)
        || crate::functions::any_function(body, |_, function| in_body(function.bytecode_proto_id, &function.body))
}

/// [`collect_write_counts`] of a whole chunk.
pub(crate) fn chunk_write_counts(body: &Block) -> FxHashMap<RcLocal, usize> {
    let mut counts = FxHashMap::default();
    if crate::functions::unshared(body) {
        crate::functions::each_ref(body, |body| own_write_counts(&body.0, &mut counts));
    } else {
        collect_write_counts(&body.0, &mut counts);
    }
    counts
}

fn own_write_counts(stmts: &[Statement], out: &mut FxHashMap<RcLocal, usize>) {
    for s in stmts {
        s.visit_local_writes(&mut |local| {
            *out.entry(local.clone()).or_default() += 1;
            true
        });
        if let Statement::SetList(list) = s {
            *out.entry(list.object_local.clone()).or_default() += 1;
        }
        crate::functions::child_blocks(s, &mut |child| own_write_counts(&child.0, out));
    }
}

/// Count writes to each local across `stmts`, recursing into nested statement
/// blocks AND closure bodies (a rebind could hide in either). Mirrors the write
/// sites `deinline::collect_written` recognises (assignment LHS, numeric/generic
/// `for` induction locals, `SetList` object) but accumulates counts. Runs once at
/// collection time (cold), not in the matching hot path.
///
/// `pub(crate)` so the statement de-inliner (`crate::deinline::collect_targets`,
/// proposal P4) shares this single source of truth instead of copying it — the
/// statement-root selector note below is load-bearing and two copies would drift.
pub(crate) fn collect_write_counts(stmts: &[Statement], out: &mut FxHashMap<RcLocal, usize>) {
    for s in stmts {
        match s {
            Statement::Assign(a) => {
                for lhs in &a.left {
                    if let LValue::Local(x) = lhs {
                        *out.entry(x.clone()).or_default() += 1;
                    }
                }
            }
            Statement::NumericFor(nf) => {
                *out.entry(nf.counter.clone()).or_default() += 1;
                collect_write_counts(&nf.block.lock().0, out);
            }
            Statement::GenericFor(gf) => {
                for x in &gf.res_locals {
                    *out.entry(x.clone()).or_default() += 1;
                }
                collect_write_counts(&gf.block.lock().0, out);
            }
            Statement::SetList(sl) => {
                *out.entry(sl.object_local.clone()).or_default() += 1;
            }
            Statement::If(f) => {
                collect_write_counts(&f.then_block.lock().0, out);
                collect_write_counts(&f.else_block.lock().0, out);
            }
            Statement::While(w) => collect_write_counts(&w.block.lock().0, out),
            Statement::Repeat(r) => collect_write_counts(&r.block.lock().0, out),
            _ => {}
        }
        visit_stmt_rvalues(s, &mut |rv| {
            write_counts_in_closures(rv, out);
            true
        });
    }
}

pub(crate) fn write_counts_in_closures(rv: &RValue, out: &mut FxHashMap<RcLocal, usize>) {
    if let RValue::Closure(c) = rv {
        collect_write_counts(&c.function.0.lock().body.0, out);
        return;
    }
    rv.visit_rvalues(&mut |child| {
        write_counts_in_closures(child, out);
        true
    });
}

fn walk_block(
    stmts: &mut Vec<Statement>,
    w: &mut Walk,
    outer_active: &[usize],
    current_func: Option<FnPtr>,
) {
    {
        let mut active: Vec<usize> = outer_active.to_vec();
        for s in stmts.iter_mut() {
            match s {
                Statement::If(f) => {
                    walk_block(
                        &mut f.then_block.lock().0,
                        w,
                        &active,
                        current_func,
                    );
                    walk_block(
                        &mut f.else_block.lock().0,
                        w,
                        &active,
                        current_func,
                    );
                }
                Statement::While(node) => walk_block(
                    &mut node.block.lock().0,
                    w,
                    &active,
                    current_func,
                ),
                Statement::Repeat(r) => walk_block(
                    &mut r.block.lock().0,
                    w,
                    &active,
                    current_func,
                ),
                Statement::NumericFor(nf) => walk_block(
                    &mut nf.block.lock().0,
                    w,
                    &active,
                    current_func,
                ),
                Statement::GenericFor(gf) => walk_block(
                    &mut gf.block.lock().0,
                    w,
                    &active,
                    current_func,
                ),
                _ => {}
            }
            visit_stmt_rvalues_mut(s, &mut |rv| {
                recurse_into_closures(rv, w, &active);
                true
            });
            if let Some(range) = target_decl_index(s, w) {
                active.extend(range);
            }
        }
    }

    let mut active: Vec<usize> = outer_active.to_vec();
    if matches!(w.round, Round::Probe) {
        let binders: FxHashSet<RcLocal> = w
            .targets
            .iter()
            .filter(|t| t.evidence && w.copies_in(current_func, t) > 0)
            .map(|t| t.f_local.clone())
            .collect();
        if !binders.is_empty() {
            crate::deinline::count_rebuilt_calls(stmts, &binders, current_func, &mut w.rebuilt);
        }
    }
    let mut present: Vec<usize> = active.iter().copied().filter(|&idx| !w.absent(idx, current_func)).collect();
    let mut index = 0;
    while index < stmts.len() {
        if matches!(w.round, Round::Normal) {
            if try_rewrite_region(&mut stmts[index..], w.targets, &present, current_func) {
                stmts.truncate(index + 1);
                break;
            }
            try_rewrite_select(stmts, index, w.targets, &present, current_func);
        }
        let s = &mut stmts[index];
        index += 1;
        if !active.is_empty() {
            visit_stmt_rvalues_mut(s, &mut |rv| {
                try_rewrite(rv, w, &active, current_func);
                true
            });
        }
        if let Some(range) = target_decl_index(s, w) {
            present.extend(range.clone().filter(|&idx| !w.absent(idx, current_func)));
            active.extend(range);
        }
    }
}

fn recurse_into_closures(
    rv: &mut RValue,
    w: &mut Walk,
    active: &[usize],
) {
    if let RValue::Closure(c) = rv {
        if w.loud.as_ref().is_some_and(|loud| !loud.holds(&c.function)) {
            return;
        }
        let fp = Arc::as_ptr(&c.function.0);
        let mut function = c.function.0.lock();
        if w.copies.is_some() {
            w.protos.insert(fp, function.bytecode_proto_id);
        }
        walk_block(&mut function.body.0, w, active, Some(fp));
        return;
    }
    rv.visit_rvalues_mut(&mut |child| {
        recurse_into_closures(child, w, active);
        true
    });
}

fn target_decl_index(s: &Statement, w: &Walk) -> Option<std::ops::Range<usize>> {
    if let Statement::Assign(a) = s
        && a.prefix
        && a.left.len() == 1
        && a.right.len() == 1
        && let LValue::Local(l) = &a.left[0]
        && let RValue::Closure(c) = &a.right[0]
        && let Some(range) = w.decl_map.get(l)
        && Arc::as_ptr(&c.function.0) == w.targets[range.start].func_ptr
    {
        return Some(range.clone());
    }
    None
}

fn try_rewrite_select(
    stmts: &mut Vec<Statement>, index: usize, targets: &[ExprTarget], active: &[usize],
    current_func: Option<FnPtr>,
) {
    if active.is_empty() || current_func.is_some_and(|p| targets.iter().any(|t| !t.evidence && t.func_ptr == p)) { return; }
    let [Statement::Assign(decl), Statement::If(_)] = &stmts[index..stmts.len().min(index + 2)] else { return; };
    if !decl.prefix || decl.parallel || decl.left.len() != 1 { return; }
    let LValue::Local(result) = &decl.left[0] else { return; };
    let result = result.clone();
    if !targets[active[0]].captures.uncaptured(&result) { return; }
    let candidate = vec![stmts[index].clone(), stmts[index + 1].clone(), crate::Return::new(vec![result.clone().into()]).into()];
    let Some(value) = arithmetic::region(&candidate, &targets[active[0]].captures) else { return; };
    let mut pick = Pick::default();
    let ordered = crate::reconstruction_search::prioritize(active, current_func.map(|p| p as usize), |i| targets[i].func_ptr as usize);
    for idx in ordered {
        let target = &targets[idx];
        if target.evidence { continue; }
        let Some(safety) = &target.arithmetic else { continue; };
        if !safety.spend_attempt() { return; }
        if let Some(found) = try_match(target, &value, current_func) {
            pick.offer(idx, found);
            if pick.settled() { return; }
        }
    }
    let Some((idx, args)) = pick.take() else { return; };
    let target = &targets[idx];
    let call = Call::new(target.f_local.clone().into(), args).reconstructed(crate::call_origins::Kind::ArithmeticDeinline);
    let value = RValue::Select(crate::Select::Call(call));
    stmts.splice(index..index + 2, [crate::Assign { node_origin: Default::default(), left: vec![result.into()], right: vec![value], prefix: true, parallel: false, compound: false}.into()]);
}

fn try_rewrite_region(
    stmts: &mut [Statement],
    targets: &[ExprTarget],
    active: &[usize],
    current_func: Option<FnPtr>,
) -> bool {
    if active.is_empty() || stmts.len() > 8 || matches!(stmts, [Statement::Return(_)]) { return false; }
    if current_func.is_some_and(|ptr| targets.iter().any(|t| !t.evidence && t.func_ptr == ptr)) { return false; }
    let Some(value) = arithmetic::region(stmts, &targets[active[0]].captures) else { return false; };
    let mut declared = FxHashSet::default();
    crate::deinline::collect_declared_locals(stmts, &mut declared);
    let mut pick = Pick::default();
    for &idx in active {
        let target = &targets[idx];
        if target.evidence { continue; }
        let Some(safety) = &target.arithmetic else { continue; };
        if current_func == Some(target.func_ptr) { continue; }
        if !safety.spend_attempt() { return false; }
        if declared.iter().any(|l| l.has_source_binding() || !target.captures.uncaptured(l)) { continue; }
        if let Some(found) = try_match(target, &value, current_func) {
            pick.offer(idx, found);
            if pick.settled() { return false; }
        }
    }
    let Some((idx, args)) = pick.take() else { return false; };
    let target = &targets[idx];
    let call = Call::new(target.f_local.clone().into(), args)
        .reconstructed(crate::call_origins::Kind::ArithmeticDeinline);
    stmts[0] = crate::Return::new(vec![call.into()]).into();
    true
}

fn try_rewrite(
    rv: &mut RValue,
    w: &mut Walk,
    active: &[usize],
    current_func: Option<FnPtr>,
) {
    let targets = w.targets;
    if active.is_empty() || current_func.is_some_and(|ptr| targets.iter().any(|t| t.protect_definition && t.func_ptr == ptr)) {
        return;
    }
    if let Some(cands) = w.by_root.get(&std::mem::discriminant(&*rv)) {
        let (mut found, mut negated) = (pick_target(rv, cands, w, active, current_func, false), false);
        if matches!(found, Some(None))
            && let Some(turned) = turned_comparison(rv)
        {
            found = pick_target(&turned, cands, w, active, current_func, true);
            negated = true;
        }
        if let Some(found) = found {
            if let Some((idx, args)) = found {
                let t = &targets[idx];
                let (rebuilt, _) = w.role(idx, current_func);
                if !matches!(w.round, Round::Normal) {
                    if rebuilt {
                        let counted = w.probed.entry((current_func, t.f_local.clone())).or_insert((0, t.proto, true));
                        counted.0 += 1;
                        counted.2 &= crate::node_origins::value(rv).is_some_and(|origin| origin.1.overlaps(t.own_lines));
                    }
                    if !rebuilt || matches!(w.round, Round::Probe) {
                        return;
                    }
                }
                let call = Call::new(RValue::Local(t.f_local.clone()), args).reconstructed(
                    if t.arithmetic.is_some() { crate::call_origins::Kind::ArithmeticDeinline }
                    else { crate::call_origins::Kind::ExpressionDeinline });
                let call = if negated {
                    RValue::Unary(crate::Unary::new(RValue::Call(call), crate::UnaryOperation::Not))
                } else {
                    RValue::Call(call)
                };
                if current_func.is_some() {
                    let (mut gone, mut new) = (Vec::new(), Vec::new());
                    crate::literal_sharing::value_locals(rv, &mut gone);
                    crate::literal_sharing::value_locals(&call, &mut new);
                    if !crate::literal_sharing::admit(current_func, &gone, &new, &FxHashSet::default()) {
                        return;
                    }
                }
                *rv = call;
                return;
            }
        }
    }
    rv.visit_rvalues_mut(&mut |child| {
        try_rewrite(child, w, active, current_func);
        true
    });
}

fn pick_target(rv: &RValue, cands: &[usize], w: &Walk, active: &[usize], current_func: Option<FnPtr>, comparison: bool) -> Option<Option<(usize, Vec<RValue>)>> {
    let targets = w.targets;
    let mut pick = Pick::default();
    let mut ordered = crate::reconstruction_search::prioritize(cands, current_func.map(|p| p as usize), |i| targets[i].func_ptr as usize);
    let rivals_from = if matches!(w.round, Round::Normal) {
        ordered.len()
    } else {
        ordered.retain(|&idx| active.contains(&idx) && w.role(idx, current_func).1);
        ordered.sort_by_key(|&idx| !w.role(idx, current_func).0);
        ordered.iter().position(|&idx| !w.role(idx, current_func).0).unwrap_or(ordered.len())
    };
    for (at, &idx) in ordered.iter().enumerate() {
        if at == rivals_from && pick.is_empty() {
            break;
        }
        if !active.contains(&idx) {
            continue;
        }
        if !w.role(idx, current_func).1 {
            continue;
        }
        let t = &targets[idx];
        if current_func == Some(t.func_ptr) || (comparison && t.arithmetic.is_some()) {
            continue;
        }
        if !t.search.spend(2048) {
            return None;
        }
        if let Some(safety) = &t.arithmetic
            && !safety.spend_attempt()
        {
            return None;
        }
        if let Some(found) = try_match(t, rv, current_func) {
            pick.offer(idx, found);
            if pick.settled() {
                break;
            }
        }
    }
    Some(pick.take())
}

fn turned_comparison(rv: &RValue) -> Option<RValue> {
    match rv {
        RValue::Binary(binary) if matches!(binary.operation, crate::BinaryOperation::Equal | crate::BinaryOperation::NotEqual) => {
            Some(crate::flatten_guards::negate(rv.clone()))
        }
        _ => None,
    }
}

/// Attempt to unify target `t`'s body `E` against the candidate subtree `rv` and,
/// if it matches under all gates, return the reconstructed argument list.
/// Upvalue local ids of every function, by its identity.
pub(super) type FunctionUpvalues = FxHashMap<usize, FxHashSet<u64>>;

pub(super) fn function_upvalues(body: &Block) -> FunctionUpvalues {
    fn visit(value: &RValue, out: &mut FunctionUpvalues) {
        if let RValue::Closure(closure) = value {
            let function = Arc::as_ptr(&closure.function.0) as usize;
            if !out.contains_key(&function) {
                let ids = closure.upvalues.iter().map(|upvalue| {
                    let (crate::Upvalue::Copy(local) | crate::Upvalue::Ref(local)) = upvalue;
                    local.stable_id()
                });
                out.insert(function, ids.collect());
                block(&closure.function.0.lock().body.0, out);
            }
            return;
        }
        value.visit_rvalues(&mut |child| { visit(child, out); true });
    }
    fn block(stmts: &[Statement], out: &mut FunctionUpvalues) {
        for statement in stmts {
            crate::deinline::visit_stmt_rvalues(statement, &mut |value| { visit(value, out); true });
            match statement {
                Statement::If(f) => {
                    block(&f.then_block.lock().0, out);
                    block(&f.else_block.lock().0, out);
                }
                Statement::While(w) => block(&w.block.lock().0, out),
                Statement::Repeat(r) => block(&r.block.lock().0, out),
                Statement::NumericFor(nf) => block(&nf.block.lock().0, out),
                Statement::GenericFor(gf) => block(&gf.block.lock().0, out),
                _ => {}
            }
        }
    }
    let mut out = FunctionUpvalues::default();
    block(&body.0, &mut out);
    out
}

fn is_register(arg: &RValue, upvalues: &FunctionUpvalues, current_func: Option<FnPtr>) -> bool {
    let RValue::Local(local) = arg else { return false };
    current_func
        .and_then(|function| upvalues.get(&(function as usize)))
        .is_none_or(|ids| !ids.contains(&local.stable_id()))
}

fn try_match(t: &ExprTarget, rv: &RValue, current_func: Option<FnPtr>) -> Option<(Vec<RValue>, Hoist)> {
    let fold = crate::deinline::fold::PureHelpers::default();
    let mut b = Bindings::default();
    let matched = if t.arithmetic.is_some() {
        arithmetic::unify(&t.ctx(&fold), &t.expr, rv, &mut b)
    } else {
        unify_rvalue(&t.ctx(&fold), &t.expr, rv, &mut b).is_ok()
    };
    if !matched {
        return None;
    }
    for (pattern, literal) in &b.equations {
        let value = crate::deinline::fold::evaluate(pattern, &|param| {
            let RValue::Literal(literal) = b.params.get(param)? else { return None; };
            crate::deinline::fold::Value::of(literal)
        }, &fold)?;
        if !value.same(&crate::deinline::fold::Value::of(literal)?) { return None; }
    }
    let mut args = Vec::with_capacity(t.param_order.len());
    for p in &t.param_order {
        match b.params.get(p) {
            Some(e) => args.push(e.clone()),
            None => return None,
        }
    }
    // Arg hoist-safety. Turning `S = E[params := args]` back into `helper(args)`
    if t.free_cells.iter().any(|local| {
        t.captures.register_of(local, current_func.map(|function| function as usize))
            && crate::evaluation_order::value_late_operand_conflict(rv, local, &t.captures.may_change(local))
    }) {
        return None;
    }
    let hoist = hoist(&t.expr, &t.param_order, &args, |a| t.captures.stable(a), |arg| {
        is_register(arg, &t.upvalues, current_func)
    }, &t.leading)?;
    let s_nodes = node_count(rv);
    let args_nodes: usize = args.iter().map(node_count).sum();
    let call_nodes = if t.arithmetic.is_some() { 2 } else { 1 };
    let floor = if t.evidence { 0 } else { NET_SAVING_FLOOR };
    if s_nodes < call_nodes + args_nodes + floor {
        return None;
    }
    Some((args.into_iter().map(crate::untruncated).collect(), hoist))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Hoist {
    Stable,
    FirstRead,
}

/// How `args` may be hoisted before the helper body `expr`, or `None` when
/// hoisting them could change what the inlined copy did.
pub(super) fn hoist(
    expr: &RValue,
    params: &[RcLocal],
    args: &[RValue],
    stable: impl Fn(&RValue) -> bool,
    register: impl Fn(&RValue) -> bool,
    leading: &crate::evaluation_order::LeadingReads,
) -> Option<Hoist> {
    let unstable: Vec<usize> = (0..args.len()).filter(|&i| !stable(&args[i])).collect();
    if unstable.is_empty() {
        return Some(Hoist::Stable);
    }
    let in_order = unstable.iter().all(|&i| reads_of(expr, &params[i]) == 1)
        && leading.admits(unstable.iter().map(|&i| (&params[i], register(&args[i]))));
    in_order.then_some(Hoist::FirstRead)
}

/// The parameters a helper body reads first ([`ExprTarget::leading`]).
pub(super) fn leading_reads(
    body: &[Statement],
    parameters: &[RcLocal],
    captures: &crate::deinline_safety::CaptureSafety,
) -> crate::evaluation_order::LeadingReads {
    let mut declared = FxHashSet::default();
    crate::deinline::collect_declared_locals(body, &mut declared);
    let facts = crate::evaluation_order::Body {
        registers: &|local| parameters.contains(local) || declared.contains(local),
        unchanged: &|value| captures.unchanged_by_calls(value),
    };
    crate::evaluation_order::LeadingReads::new(body, parameters, |_| true, &facts)
}

#[derive(Default)]
pub(super) struct Pick {
    best: Option<(usize, Vec<RValue>, Hoist)>,
    tied: bool,
}

impl Pick {
    pub(super) fn offer(&mut self, target: usize, (args, hoist): (Vec<RValue>, Hoist)) {
        match &self.best {
            Some((.., best)) if *best < hoist => {}
            Some((.., best)) if *best == hoist => self.tied = true,
            _ => {
                self.best = Some((target, args, hoist));
                self.tied = false;
            }
        }
    }

    /// Whether no later offer can change the outcome: a tie of stable matches.
    pub(super) fn settled(&self) -> bool {
        self.tied && matches!(self.best, Some((.., Hoist::Stable)))
    }

    /// Whether nothing was offered yet.
    pub(super) fn is_empty(&self) -> bool {
        self.best.is_none()
    }

    pub(super) fn take(self) -> Option<(usize, Vec<RValue>)> {
        if self.tied {
            crate::reconstruction_stats::refuse_site("ambiguous_expression");
            return None;
        }
        let (target, args, _) = self.best?;
        Some((target, args))
    }
}

fn reads_of(value: &RValue, local: &RcLocal) -> usize {
    let mut reads = usize::from(matches!(value, RValue::Local(read) if read == local));
    value.visit_rvalues(&mut |child| {
        reads += reads_of(child, local);
        true
    });
    reads
}

fn node_count(rv: &RValue) -> usize {
    let mut children = 0;
    rv.visit_rvalues(&mut |child| { children += node_count(child); true });
    1 + children
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod differential;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Assign, Binary, BinaryOperation, Closure, Function, Global, Index, Literal, Local, Return,
        Unary, UnaryOperation,
    };
    use by_address::ByAddress;

    fn local(name: &str) -> RcLocal {
        RcLocal::new(Local::new(Some(name.to_string())))
    }
    fn lv(l: &RcLocal) -> RValue {
        RValue::Local(l.clone())
    }
    fn global(name: &str) -> RValue {
        RValue::Global(Global::from(name))
    }
    fn string(s: &str) -> RValue {
        RValue::Literal(Literal::String(s.as_bytes().to_vec()))
    }
    fn number(n: f64) -> RValue {
        RValue::Literal(Literal::Number(n))
    }
    fn bin(l: RValue, op: BinaryOperation, r: RValue) -> RValue {
        RValue::Binary(Binary::new(l, r, op))
    }
    fn not_rv(v: RValue) -> RValue {
        RValue::Unary(Unary {
            node_origin: Default::default(),
            value: Box::new(v),
            operation: UnaryOperation::Not,
        })
    }
    fn call(callee: RValue, args: Vec<RValue>) -> RValue {
        RValue::Call(Call::new(callee, args))
    }

    fn num_positive(v: &RValue) -> RValue {
        bin(
            bin(
                call(global("typeof"), vec![v.clone()]),
                BinaryOperation::Equal,
                string("number"),
            ),
            BinaryOperation::And,
            bin(v.clone(), BinaryOperation::GreaterThan, number(0.0)),
        )
    }

    fn helper_decl(
        f: &RcLocal,
        name: &str,
        params: Vec<RcLocal>,
        body: Vec<Statement>,
    ) -> Statement {
        let func = Arc::new(Mutex::new(Function {
            name: Some(name.to_string()),
            parameters: params,
            body: Block(body),
            ..Default::default()
        }));
        Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(f.clone())],
            right: vec![RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(func),
                upvalues: vec![],
            })],
            prefix: true,
            parallel: false, compound: false,
        })
    }

    fn local_decl(r: &RcLocal, rhs: RValue) -> Statement {
        Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(r.clone())],
            right: vec![rhs],
            prefix: true,
            parallel: false, compound: false,
        })
    }

    fn rhs_of(s: &Statement) -> &RValue {
        match s {
            Statement::Assign(a) => &a.right[0],
            _ => panic!("expected assign"),
        }
    }

    #[test]
    fn expression_helpers_do_not_confuse_copied_and_current_upvalues() {
        let cell = local("cell");
        let helper = local("helper");
        for (copy, reassign) in [(true, false), (true, true), (false, true)] {
            let mut declaration = helper_decl(&helper, "helper", vec![],
                vec![Return::new(vec![num_positive(&lv(&cell))]).into()]);
            let Statement::Assign(assign) = &mut declaration else { unreachable!() };
            let RValue::Closure(closure) = &mut assign.right[0] else { unreachable!() };
            closure.upvalues.push(if copy { crate::Upvalue::Copy(cell.clone()) } else { crate::Upvalue::Ref(cell.clone()) });
            let mut statements = vec![local_decl(&cell, number(1.0)), declaration];
            if reassign { statements.push(Assign::new(vec![cell.clone().into()], vec![number(2.0)]).into()); }
            let targets = collect_expr_targets(&Block(statements), false, None, None);
            assert_eq!(targets.len(), usize::from(!copy || !reassign));
        }
    }

    fn is_call_to(rv: &RValue, f: &RcLocal) -> bool {
        matches!(rv, RValue::Call(c) | RValue::Select(crate::Select::Call(c))
            if matches!(c.value.as_ref(), RValue::Local(l) if l == f))
    }

    #[test]
    fn a_literal_evaluated_for_an_argument_of_a_rebuilt_call_goes_into_it() {
        let sorter = local("sorter");
        let rebuilt = |argument: RValue| {
            RValue::Call(
                Call::new(lv(&sorter), vec![argument, RValue::Literal(Literal::Boolean(true))])
                    .reconstructed(crate::call_origins::Kind::ExpressionDeinline),
            )
        };
        let binders = FxHashSet::from_iter([sorter.clone()]);
        let (x, t) = (RcLocal::default(), local("t"));
        let store = |value: RValue| {
            Statement::Assign(Assign::new(
                vec![LValue::Index(Index::new(lv(&t), string("a")))],
                vec![value],
            ))
        };
        let mut block = vec![local_decl(&x, string("Order")), store(rebuilt(lv(&x)))];
        fold_literal_arguments(&mut block, &binders);
        assert_eq!(block.len(), 1);
        assert_eq!(rhs_of(&block[0]), &rebuilt(string("Order")));
        let y = RcLocal::default();
        let mut block = vec![local_decl(&y, string("Order")), store(rebuilt(lv(&y))), store(lv(&y))];
        fold_literal_arguments(&mut block, &binders);
        assert_eq!(block.len(), 3);
        let z = RcLocal::default();
        let mut block = vec![local_decl(&z, string("Order")), store(rebuilt(lv(&z)))];
        fold_literal_arguments(&mut block, &FxHashSet::default());
        assert_eq!(block.len(), 2);
    }

    #[test]
    fn arguments_that_run_code_hoist_only_into_the_leading_reads_of_their_parameters() {
        let (t, u, x) = (local("t"), local("u"), local("x"));
        let plain = |arg: &RValue| !matches!(arg, RValue::Call(_));
        let register = |arg: &RValue| matches!(arg, RValue::Local(_));
        let runs_code = || call(global("f"), vec![]);
        let pi = RValue::Index(Index::new(global("math"), string("pi")));
        let field = RValue::Index(Index::new(lv(&x), string("y")));
        let unchanged = |_: &RValue| true;
        let leading = |body: &RValue, params: &[RcLocal], unchanged: &dyn Fn(&RValue) -> bool| {
            let facts = crate::evaluation_order::Body { registers: &|_| true, unchanged };
            let body: Statement = crate::Return::new(vec![body.clone()]).into();
            crate::evaluation_order::LeadingReads::new(std::slice::from_ref(&body), params, |_| true, &facts)
        };
        let hoist_into = |body: RValue| {
            let leading = leading(&body, std::slice::from_ref(&t), &unchanged);
            hoist(&body, std::slice::from_ref(&t), &[runs_code()], plain, register, &leading)
        };

        let sum = bin(lv(&t), BinaryOperation::Add, lv(&u));
        let params = [t.clone(), u.clone()];
        assert!(hoist(&sum, &params, &[lv(&x), number(1.0)], plain, register, &leading(&sum, &params, &unchanged)) == Some(Hoist::Stable));
        let first = bin(bin(pi, BinaryOperation::Mul, lv(&t)), BinaryOperation::Sub, lv(&x));
        assert!(hoist_into(first) == Some(Hoist::FirstRead));
        assert!(hoist_into(bin(call(global("g"), vec![]), BinaryOperation::Add, lv(&t))).is_none());
        assert!(hoist_into(bin(field, BinaryOperation::Add, lv(&t))).is_none());
        assert!(hoist_into(bin(lv(&t), BinaryOperation::Add, lv(&t))).is_none());
        assert!(hoist_into(bin(lv(&x), BinaryOperation::And, lv(&t))).is_none());
        let both = bin(lv(&t), BinaryOperation::Add, lv(&u));
        let calls = [runs_code(), runs_code()];
        assert!(hoist(&both, &params, &calls, plain, register, &leading(&both, &params, &unchanged)) == Some(Hoist::FirstRead));
        let reversed = [u.clone(), t.clone()];
        assert!(hoist(&both, &reversed, &calls, plain, register, &leading(&both, &reversed, &unchanged)).is_none());
        let between = bin(bin(lv(&t), BinaryOperation::Add, call(global("g"), vec![])), BinaryOperation::Add, lv(&u));
        assert!(hoist(&between, &params, &calls, plain, register, &leading(&between, &params, &unchanged)).is_none());
        let changed = |value: &RValue| !matches!(value, RValue::Local(local) if *local == x);
        let product = bin(lv(&x), BinaryOperation::Mul, lv(&t));
        let first = leading(&product, std::slice::from_ref(&t), &changed);
        assert!(hoist(&product, std::slice::from_ref(&t), &[runs_code()], plain, register, &first) == Some(Hoist::FirstRead));
        let held = local("register");
        let unstable = |arg: &RValue| !matches!(arg, RValue::Local(local) if *local == held);
        assert!(hoist(&product, std::slice::from_ref(&t), &[lv(&held)], unstable, register, &first).is_none());
    }

    #[test]
    fn a_match_with_stable_arguments_outranks_a_reordered_one() {
        let args = |n: f64| vec![number(n)];
        let mut pick = Pick::default();
        pick.offer(0, (args(0.0), Hoist::FirstRead));
        pick.offer(1, (args(1.0), Hoist::Stable));
        pick.offer(2, (args(2.0), Hoist::FirstRead));
        assert!(!pick.settled());
        assert!(matches!(pick.take(), Some((1, _))));

        let mut tied = Pick::default();
        tied.offer(0, (args(0.0), Hoist::FirstRead));
        tied.offer(1, (args(1.0), Hoist::FirstRead));
        assert!(!tied.settled(), "a stable match could still win");
        tied.offer(2, (args(2.0), Hoist::Stable));
        tied.offer(3, (args(3.0), Hoist::Stable));
        assert!(tied.settled());
        assert!(tied.take().is_none());
    }

    #[test]
    fn recovers_inlined_expression() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        let caller = block.0.last().unwrap();
        let rv = rhs_of(caller);
        assert!(is_call_to(rv, &f), "expected isNumPositive(x), got {rv:?}");
        if let RValue::Call(c) = rv {
            assert_eq!(c.arguments.len(), 1);
            assert!(matches!(&c.arguments[0], RValue::Local(l) if *l == x));
        }
    }

    #[test]
    fn recovers_under_not() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, not_rv(num_positive(&lv(&x)))),
        ]);
        expr_deinline(&mut block);
        let rv = rhs_of(block.0.last().unwrap());
        match rv {
            RValue::Unary(u) if u.operation == UnaryOperation::Not => {
                assert!(is_call_to(&u.value, &f), "expected not isNumPositive(x)");
            }
            _ => panic!("expected `not isNumPositive(x)`, got {rv:?}"),
        }
    }

    #[test]
    fn refuses_side_effecting_arg() {
        let f = local("isNumPositive");
        let p = local("p");
        let r = local("r");
        let get_x = || call(global("getX"), vec![]);
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&get_x())),
        ]);
        expr_deinline(&mut block);
        let rv = rhs_of(block.0.last().unwrap());
        assert!(!is_call_to(rv, &f), "side-effecting arg must be refused");
        assert!(
            matches!(rv, RValue::Binary(_)),
            "expression must stay inlined"
        );
    }

    #[test]
    fn refuses_out_of_scope_use() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let mut block = Block(vec![
            local_decl(&r, num_positive(&lv(&x))),
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
        ]);
        expr_deinline(&mut block);
        let rv = rhs_of(&block.0[0]);
        assert!(
            !is_call_to(rv, &f),
            "out-of-scope use must not be rewritten"
        );
    }

    #[test]
    fn refuses_trivial_helper() {
        let f = local("isPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let triv = |v: &RValue| bin(v.clone(), BinaryOperation::GreaterThan, number(0.0));
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isPositive",
                vec![p.clone()],
                vec![Return::new(vec![triv(&lv(&p))]).into()],
            ),
            local_decl(&r, triv(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "trivial helper must be refused"
        );
    }

    #[test]
    fn refuses_recursive_helper() {
        let f = local("rec");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let body_e = |v: &RValue, fl: &RcLocal| {
            bin(
                bin(
                    call(global("typeof"), vec![v.clone()]),
                    BinaryOperation::Equal,
                    string("number"),
                ),
                BinaryOperation::And,
                lv(fl),
            )
        };
        let mut block = Block(vec![
            helper_decl(
                &f,
                "rec",
                vec![p.clone()],
                vec![Return::new(vec![body_e(&lv(&p), &f)]).into()],
            ),
            local_decl(&r, body_e(&lv(&x), &f)),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "recursive helper must be refused"
        );
    }

    #[test]
    fn param_consistency_blocks_divergent_args() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let y = local("y");
        let r = local("r");
        let diverged = bin(
            bin(
                call(global("typeof"), vec![lv(&x)]),
                BinaryOperation::Equal,
                string("number"),
            ),
            BinaryOperation::And,
            bin(lv(&y), BinaryOperation::GreaterThan, number(0.0)),
        );
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, diverged),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "inconsistent param binding must refuse"
        );
    }

    #[test]
    fn ambiguity_refused() {
        let f1 = local("checkA");
        let f2 = local("checkB");
        let p1 = local("p");
        let p2 = local("q");
        let x = local("x");
        let r = local("r");
        let mut block = Block(vec![
            helper_decl(
                &f1,
                "checkA",
                vec![p1.clone()],
                vec![Return::new(vec![num_positive(&lv(&p1))]).into()],
            ),
            helper_decl(
                &f2,
                "checkB",
                vec![p2.clone()],
                vec![Return::new(vec![num_positive(&lv(&p2))]).into()],
            ),
            local_decl(&r, num_positive(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        let rv = rhs_of(block.0.last().unwrap());
        assert!(
            !is_call_to(rv, &f1) && !is_call_to(rv, &f2),
            "ambiguous match must be refused"
        );
    }

    #[test]
    fn idempotent_second_run_is_noop() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        let after_first = format!("{block}");
        expr_deinline(&mut block);
        let after_second = format!("{block}");
        assert_eq!(after_first, after_second, "second run must be a no-op");
    }

    #[test]
    fn refuses_call_rooted_helper() {
        let f = local("getThing");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let e = |v: &RValue| {
            call(
                global("transform"),
                vec![call(global("typeof"), vec![v.clone()]), string("number")],
            )
        };
        let mut block = Block(vec![
            helper_decl(
                &f,
                "getThing",
                vec![p.clone()],
                vec![Return::new(vec![e(&lv(&p))]).into()],
            ),
            local_decl(&r, e(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "Call-rooted helper must not be a target"
        );
    }

    #[test]
    fn refuses_throwing_compound_arg() {
        let f = local("isNumPositive");
        let p = local("p");
        let a = local("a");
        let b = local("b");
        let r = local("r");
        let sum = || bin(lv(&a), BinaryOperation::Add, lv(&b));
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&sum())),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "throwing compound arg must be refused"
        );
    }

    #[test]
    fn accepts_literal_arg() {
        let f = local("isNumPositive");
        let p = local("p");
        let r = local("r");
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&number(5.0))),
        ]);
        expr_deinline(&mut block);
        let rv = rhs_of(block.0.last().unwrap());
        assert!(is_call_to(rv, &f), "literal arg should be accepted");
        if let RValue::Call(c) = rv {
            assert!(matches!(&c.arguments[0], RValue::Literal(Literal::Number(n)) if *n == 5.0));
        }
    }

    #[test]
    fn refuses_reassigned_helper() {
        let f = local("isNumPositive");
        let p = local("p");
        let x = local("x");
        let r = local("r");
        let reassign = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(f.clone())],
            right: vec![global("otherFn")],
            prefix: false,
            parallel: false, compound: false,
        });
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            reassign,
            local_decl(&r, num_positive(&lv(&x))),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "reassigned helper must be refused"
        );
    }

    #[test]
    fn refuses_field_access_arg() {
        let f = local("isNumPositive");
        let p = local("p");
        let obj = local("obj");
        let r = local("r");
        let field = RValue::Index(Index::new(lv(&obj), string("field")));
        let mut block = Block(vec![
            helper_decl(
                &f,
                "isNumPositive",
                vec![p.clone()],
                vec![Return::new(vec![num_positive(&lv(&p))]).into()],
            ),
            local_decl(&r, num_positive(&field)),
        ]);
        expr_deinline(&mut block);
        assert!(
            !is_call_to(rhs_of(block.0.last().unwrap()), &f),
            "field-access arg must be refused"
        );
    }

    fn adjust_decl(f: &RcLocal) -> Statement {
        let value = local("value");
        let bias = local("bias");
        let mut decl = helper_decl(f, "adjust", vec![value.clone(), bias.clone()], vec![
            crate::If::new(
                bin(lv(&value), BinaryOperation::LessThan, number(0.0)),
                Block(vec![Return::new(vec![lv(&bias)]).into()]),
                Block(vec![
                    Return::new(vec![bin(
                        bin(lv(&value), BinaryOperation::Mul, number(2.0)),
                        BinaryOperation::Add,
                        lv(&bias),
                    )])
                    .into(),
                ]),
            )
            .into(),
        ]);
        if let Statement::Assign(a) = &mut decl {
            if let RValue::Closure(c) = &mut a.right[0] {
                c.function.0.lock().bytecode_proto_id = Some(1);
            }
        }
        decl
    }

    fn adjust_copy(value: RValue, bias: RValue) -> RValue {
        bin(
            bin(
                bin(value.clone(), BinaryOperation::LessThan, number(0.0)),
                BinaryOperation::And,
                bias.clone(),
            ),
            BinaryOperation::Or,
            bin(
                bin(value, BinaryOperation::Mul, number(2.0)),
                BinaryOperation::Add,
                bias,
            ),
        )
    }

    #[test]
    fn folded_vector_components_require_exact_bound_arguments() {
        use BinaryOperation::{Add, Mul, Sub};
        let f = local("reflect");
        let value = local("value");
        let normal = local("normal");
        let input = local("input");
        let output = local("output");
        let component = |value: RValue, axis| Index::new(value, string(axis)).into();
        let reflected = |value: RValue, normal: RValue, xyz: [RValue; 3]| {
            let dot = bin(bin(bin(component(value.clone(), "X"), Mul, xyz[0].clone()), Add,
                bin(component(value.clone(), "Y"), Mul, xyz[1].clone())), Add,
                bin(component(value.clone(), "Z"), Mul, xyz[2].clone()));
            bin(value, Sub, bin(normal, Mul, bin(number(2.0), Mul, dot)))
        };
        let body = reflected(lv(&value), lv(&normal),
            ["X", "Y", "Z"].map(|axis| component(lv(&normal), axis)));
        for (normal_arg, y, expected) in [
            (Literal::Vector(0.0, 1.0, 0.0).into(), 1.0, true),
            (Literal::Vector(0.0, 1.0, 0.0).into(), 2.0, false),
            (Literal::Vector(0.0, -0.0, 0.0).into(), 0.0, false),
            (lv(&normal), 1.0, false),
            (call(global("makeNormal"), vec![]), 1.0, false),
        ] {
            let mut block = Block(vec![helper_decl(&f, "reflect", vec![value.clone(), normal.clone()],
                vec![Return::new(vec![body.clone()]).into()]),
                local_decl(&output, reflected(lv(&input), normal_arg, [number(0.0), number(y), number(0.0)]))]);
            expr_deinline(&mut block);
            assert_eq!(is_call_to(rhs_of(&block.0[1]), &f), expected, "{block}");
        }
    }

    #[test]
    fn named_arithmetic_recovers_two_scalar_calls_and_marks_inference() {
        let f = local("adjust");
        let x = local("x");
        let next = local("next");
        let a = local("a");
        let b = local("b");
        let mut block = Block(vec![
            adjust_decl(&f),
            local_decl(&a, adjust_copy(lv(&x), number(3.0))),
            local_decl(&next, bin(lv(&x), BinaryOperation::Add, number(1.0))),
            local_decl(&b, adjust_copy(lv(&next), number(3.0))),
        ]);
        expr_deinline(&mut block);
        assert!(block.0.iter().all(|statement| !matches!(statement, Statement::Comment(_))));
        for (index, argument) in [(1, &x), (3, &next)] {
            let RValue::Call(call) = rhs_of(&block.0[index]) else {
                panic!("missing call");
            };
            assert!(is_call_to(rhs_of(&block.0[index]), &f));
            assert!(call.is_inferred());
            assert_eq!(call.arguments, vec![lv(argument), number(3.0)]);
        }
        let before = block.to_string();
        expr_deinline(&mut block);
        assert_eq!(before, block.to_string());
    }

    #[test]
    fn named_arithmetic_refuses_false_nil_and_compound_arguments() {
        let f = local("adjust");
        let x = local("x");
        let r = local("r");
        for (value, bias) in [
            (lv(&x), Literal::Boolean(false).into()),
            (lv(&x), Literal::Nil.into()),
            (lv(&x), lv(&local("unknownTruth"))),
            (bin(lv(&x), BinaryOperation::Add, number(1.0)), number(3.0)),
            (call(global("nextValue"), vec![]), number(3.0)),
        ] {
            let mut block = Block(vec![
                adjust_decl(&f),
                local_decl(&r, adjust_copy(value, bias)),
            ]);
            let before = block.to_string();
            expr_deinline(&mut block);
            assert_eq!(before, block.to_string());
        }
    }

    #[test]
    fn named_arithmetic_requires_prototype_and_unambiguous_helper() {
        let f = local("adjust");
        let x = local("x");
        let r = local("r");
        for ambiguous in [false, true] {
            let decl = adjust_decl(&f);
            if !ambiguous {
                let RValue::Closure(c) = rhs_of(&decl) else {
                    unreachable!();
                };
                c.function.0.lock().bytecode_proto_id = None;
            }
            let mut block = Block(vec![decl]);
            if ambiguous {
                block.0.push(adjust_decl(&local("alsoAdjust")));
            }
            block
                .0
                .push(local_decl(&r, adjust_copy(lv(&x), number(3.0))));
            let before = block.to_string();
            expr_deinline(&mut block);
            assert_eq!(before, block.to_string());
        }
    }

    #[test]
    fn named_arithmetic_refuses_reference_captured_argument() {
        let f = local("adjust");
        let x = local("x");
        let callback = local("mutate");
        let r = local("r");
        let decl = helper_decl(&callback, "mutate", vec![], vec![
            Assign {
                node_origin: Default::default(),
                left: vec![LValue::Local(x.clone())],
                right: vec![number(9.0)],
                prefix: false,
                parallel: false, compound: false,
            }
            .into(),
        ]);
        let mut decl = decl;
        if let Statement::Assign(a) = &mut decl {
            if let RValue::Closure(c) = &mut a.right[0] {
                c.upvalues.push(crate::Upvalue::Ref(x.clone()));
            }
        }
        let mut block = Block(vec![
            adjust_decl(&f),
            decl,
            local_decl(&r, adjust_copy(lv(&x), number(3.0))),
        ]);
        let before = block.to_string();
        expr_deinline(&mut block);
        assert_eq!(before, block.to_string());
    }

    #[test]
    fn legacy_expression_refuses_cell_changed_by_a_call_or_metamethod() {
        for copy in [false, true] {
            let f = local("positive"); let p = local("p"); let x = local("x");
            let mut writer = helper_decl(&local("writer"), "writer", vec![], vec![
                Assign::new(vec![x.clone().into()], vec![number(-1.0)]).into()
            ]);
            if let Statement::Assign(a) = &mut writer {
                if let RValue::Closure(c) = &mut a.right[0] {
                    c.upvalues.push(if copy { crate::Upvalue::Copy(x.clone()) } else { crate::Upvalue::Ref(x.clone()) });
                }
            }
            let mut block = Block(vec![
                helper_decl(&f, "positive", vec![p.clone()], vec![Return::new(vec![num_positive(&lv(&p))]).into()]),
                writer,
                local_decl(&local("result"), num_positive(&lv(&x))),
            ]);
            expr_deinline(&mut block);
            assert_eq!(is_call_to(rhs_of(block.0.last().unwrap()), &f), copy);
        }
    }

    #[test]
    fn scalar_region_normalizes_lets_on_either_side_without_duplicating_effects() {
        fn sum(value: RValue) -> RValue {
            bin(bin(value, BinaryOperation::Add, number(3.0)), BinaryOperation::Add, number(4.0))
        }
        for helper_let in [false, true] {
            let f = local("scale"); let p = local("p"); let temp = local("product");
            let x = local("x"); let site = local("v");
            let product = |v| bin(v, BinaryOperation::Mul, number(2.0));
            let body = if helper_let {
                vec![local_decl(&temp, product(lv(&p))), Return::new(vec![sum(lv(&temp))]).into()]
            } else { vec![Return::new(vec![sum(product(lv(&p)))]).into()] };
            let mut declaration = helper_decl(&f, "scale", vec![p], body);
            if let Statement::Assign(a) = &mut declaration {
                if let RValue::Closure(c) = &mut a.right[0] { c.function.0.lock().bytecode_proto_id = Some(7); }
            }
            let mut block = Block(vec![declaration]);
            if helper_let { block.0.push(Return::new(vec![sum(product(lv(&x)))]).into()); }
            else { block.0.extend([local_decl(&site, product(lv(&x))), Return::new(vec![sum(lv(&site))]).into()]); }
            expr_deinline(&mut block);
            let Statement::Return(ret) = block.0.last().unwrap() else { panic!(); };
            assert!(is_call_to(&ret.values[0], &f), "{}", block);
        }
        let p = local("p"); let t = local("t");
        let product = bin(lv(&p), BinaryOperation::Mul, number(2.0));
        for tail in [
            bin(lv(&t), BinaryOperation::Add, lv(&t)),
            bin(bin(lv(&p), BinaryOperation::Add, number(1.0)), BinaryOperation::Add, lv(&t)),
            crate::IfExpression::new(lv(&p), lv(&t), number(0.0)).into(),
        ] {
            assert!(arithmetic::region(&[local_decl(&t, product.clone()), Return::new(vec![tail]).into()], &crate::deinline_safety::CaptureSafety::default()).is_none());
        }
    }

    #[test]
    fn scalar_phi_normalization_preserves_false_nil_and_branch_arity() {
        let f = local("adjust"); let x = local("x"); let result = local("v");
        let branch = crate::If::new(
            bin(lv(&x), BinaryOperation::LessThan, number(0.0)),
            Block(vec![Assign::new(vec![result.clone().into()], vec![Literal::Boolean(false).into()]).into()]),
            Block(vec![Assign::new(vec![result.clone().into()], vec![bin(bin(lv(&x), BinaryOperation::Mul, number(2.0)), BinaryOperation::Add, Literal::Boolean(false).into())]).into()]),
        );
        let mut block = Block(vec![adjust_decl(&f),
            Assign { node_origin: Default::default(), left: vec![result.clone().into()], right: vec![], prefix: true, parallel: false, compound: false}.into(),
            branch.into(), Return::new(vec![lv(&result)]).into()]);
        expr_deinline(&mut block);
        let Statement::Return(ret) = block.0.last().unwrap() else { panic!(); };
        let RValue::Call(call) = &ret.values[0] else { panic!("{}", block); };
        assert_eq!(call.arguments, vec![lv(&x), Literal::Boolean(false).into()]);

        let nil_region = vec![
            Assign { node_origin: Default::default(), left: vec![result.clone().into()], right: vec![], prefix: true, parallel: false, compound: false}.into(),
            crate::If::new(lv(&x), Block(vec![Assign::new(vec![result.clone().into()], vec![number(7.0)]).into()]), Block::default()).into(),
            Return::new(vec![lv(&result)]).into(),
        ];
        let RValue::IfExpression(select) = arithmetic::region(&nil_region, &crate::deinline_safety::CaptureSafety::default()).unwrap() else { panic!(); };
        assert!(matches!(&*select.else_value, RValue::Literal(Literal::Nil)));
        let mut tuple = nil_region.clone();
        tuple[2] = Return::new(vec![lv(&result), number(2.0)]).into();
        assert!(arithmetic::region(&tuple, &crate::deinline_safety::CaptureSafety::default()).is_none());
        let mut late = nil_region;
        late.insert(2, Assign::new(vec![result.into()], vec![number(8.0)]).into());
        assert!(arithmetic::region(&late, &crate::deinline_safety::CaptureSafety::default()).is_none());
    }

    #[test]
    fn early_scalar_phi_keeps_multiuse_result_and_ambiguous_helpers() {
        for ambiguous in [false, true] {
            let f = local("adjust"); let other = local("alsoAdjust");
            let x = local("x"); let result = local("selected");
            let mut statements = vec![adjust_decl(&f)];
            if ambiguous { statements.push(adjust_decl(&other)); }
            statements.extend([
                Assign { node_origin: Default::default(), left: vec![result.clone().into()], right: vec![], prefix: true, parallel: false, compound: false}.into(),
                crate::If::new(
                    bin(lv(&x), BinaryOperation::LessThan, number(0.0)),
                    Block(vec![Assign::new(vec![result.clone().into()], vec![number(3.0)]).into()]),
                    Block(vec![Assign::new(vec![result.clone().into()], vec![bin(bin(lv(&x), BinaryOperation::Mul, number(2.0)), BinaryOperation::Add, number(3.0))]).into()]),
                ).into(),
                Return::new(vec![lv(&result), lv(&result)]).into(),
            ]);
            let mut block = Block(statements);
            let before = block.to_string();
            arithmetic_deinline_early(&mut block);
            if ambiguous {
                assert_eq!(before, block.to_string());
                expr_deinline(&mut block);
                assert_eq!(before, block.to_string());
            }
            else {
                let assign = block.0.iter().find_map(|s| match s {
                    Statement::Assign(a) if a.left == vec![LValue::Local(result.clone())] => Some(a),
                    _ => None,
                }).unwrap();
                assert!(is_call_to(&assign.right[0], &f), "{block}");
                let ret = block.0.last().unwrap().as_return().unwrap();
                assert_eq!(ret.values, vec![lv(&result), lv(&result)]);
            }
        }
    }

    #[test]
    fn named_arithmetic_keeps_operator_order_and_literal_bits() {
        let f = local("adjust");
        let x = local("x");
        let r = local("r");
        for swap in [false, true] {
            let mut expression = adjust_copy(lv(&x), number(3.0));
            let RValue::Binary(or) = &mut expression else {
                unreachable!();
            };
            if swap {
                let RValue::Binary(add) = &mut *or.right else {
                    unreachable!();
                };
                std::mem::swap(&mut add.left, &mut add.right);
            } else {
                let RValue::Binary(and) = &mut *or.left else {
                    unreachable!();
                };
                let RValue::Binary(lt) = &mut *and.left else {
                    unreachable!();
                };
                lt.right = Box::new(number(-0.0));
            }
            let mut block = Block(vec![adjust_decl(&f), local_decl(&r, expression)]);
            let before = block.to_string();
            expr_deinline(&mut block);
            assert_eq!(before, block.to_string());
        }
    }

    #[test]
    fn named_arithmetic_target_budget_disables_family_without_guessing() {
        let mut block = Block(
            (0..=arithmetic::MAX_TARGETS)
                .map(|i| adjust_decl(&local(&format!("adjust{i}"))))
                .collect(),
        );
        block.0.push(local_decl(
            &local("r"),
            adjust_copy(lv(&local("x")), number(3.0)),
        ));
        let before = block.to_string();
        expr_deinline(&mut block);
        assert_eq!(before, block.to_string());
    }

    #[test]
    fn named_arithmetic_handles_early_return_and_false_if_expression() {
        let f = local("adjust");
        let x = local("x");
        let r = local("r");
        let decl = adjust_decl(&f);
        let RValue::Closure(c) = rhs_of(&decl) else {
            unreachable!();
        };
        {
            let mut function = c.function.0.lock();
            let Statement::If(branch) = &function.body.0[0] else {
                unreachable!();
            };
            let tail = std::mem::take(&mut branch.else_block.lock().0);
            function.body.0.extend(tail);
        }
        let expression = crate::IfExpression::new(
            bin(lv(&x), BinaryOperation::LessThan, number(0.0)),
            Literal::Boolean(false).into(),
            bin(
                bin(lv(&x), BinaryOperation::Mul, number(2.0)),
                BinaryOperation::Add,
                Literal::Boolean(false).into(),
            ),
        )
        .into();
        let mut block = Block(vec![decl, local_decl(&r, expression)]);
        expr_deinline(&mut block);
        assert!(is_call_to(rhs_of(block.0.last().unwrap()), &f));
    }
}
