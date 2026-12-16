//! De-inliner: reverses Luau `-O2` function inlining.
//!
//! The Roblox Luau compiler at `-O2` inlines small local functions: it copies
//! the callee's body into each caller's bytecode at the call site. medal
//! faithfully reproduces that, so the output shows the function inlined
//! everywhere instead of called. This pass detects those inlined regions and
//! rewrites them back into real calls `funcName(args)`. Each rebuilt call
//! carries its `rebuilt` attribute; the formatter prints the site comment and
//! the definition's count from it, so no marker statement enters the tree.
//!
//! Correctness is paramount: the pass is verification-gated. It only converts a
//! region when it can structurally *prove* the region is a context-specialised
//! copy of a recovered function body (under a substitution that yields the
//! arguments). Anything unproven is left exactly as-is. See the per-function /
//! per-site refusal gates below — when in doubt, REFUSE.
//!
//! Approach: canonicalise the early-return ⇄ guard duality that inlining
//! introduces (the inverse of `flatten_guards`), then structurally unify the
//! recovered body against a candidate statement-region — treating the function's
//! parameters and own locals as binding-holes and requiring everything else
//! (upvalues by pointer identity, globals, method/field names, literals,
//! operators, node kinds) to match exactly.

mod constant_copies;
pub(crate) mod kept_constants;
mod local_queries;
pub mod evidence;
pub(crate) mod fold;
mod statement_values;
mod text;
pub(crate) use statement_values::{visit_stmt_rvalues, visit_stmt_rvalues_mut};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use triomphe::Arc;

use crate::{
    Assign, Binary, BinaryOperation, Block, Call, Closure, Function, GenericFor, If,
    LValue, Literal, LocalRw, MethodCall, NumericFor, RValue, RcLocal, Reduce, Repeat, Return,
    Select, SideEffects, Statement, Table, Traverse, Unary, UnaryOperation, Upvalue, While,
};

type FnPtr = *const Mutex<Function>;

#[doc(hidden)]
pub mod dprof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[inline(always)]
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var("MEDAL_PROF").is_ok())
    }
    #[inline(always)]
    pub fn inc(c: &AtomicU64, n: u64) {
        if on() {
            c.fetch_add(n, Ordering::Relaxed);
        }
    }
    pub static COLLECT_TARGETS_US: AtomicU64 = AtomicU64::new(0);
    pub static CANON_TOP_LEN_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static CANON_TOP_LEN_US: AtomicU64 = AtomicU64::new(0);
    pub static CANON_RECURSE_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static CANON_RECURSE_US: AtomicU64 = AtomicU64::new(0);
    pub static UNIFY_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static UNIFY_US: AtomicU64 = AtomicU64::new(0);
    pub static MATCH_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static MATCH_US: AtomicU64 = AtomicU64::new(0);
    pub static WIDTH_ITERS: AtomicU64 = AtomicU64::new(0);
    pub static COLLAPSE_US: AtomicU64 = AtomicU64::new(0);
    pub static ITERATIONS: AtomicU64 = AtomicU64::new(0);
    pub static BHR_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static BHR_US: AtomicU64 = AtomicU64::new(0);

    pub fn dump() {
        if std::env::var("MEDAL_PROF").is_err() {
            return;
        }
        eprintln!("---- DEINLINE PROF (times in ns) ----");
        for (n, v) in [
            ("iterations", &ITERATIONS),
            ("collect_targets_us", &COLLECT_TARGETS_US),
            ("match_calls", &MATCH_CALLS),
            ("match_us", &MATCH_US),
            ("width_iters", &WIDTH_ITERS),
            ("canon_top_len_calls", &CANON_TOP_LEN_CALLS),
            ("canon_top_len_us", &CANON_TOP_LEN_US),
            ("canon_recurse_calls", &CANON_RECURSE_CALLS),
            ("canon_recurse_us", &CANON_RECURSE_US),
            ("unify_calls", &UNIFY_CALLS),
            ("unify_us", &UNIFY_US),
            ("block_has_return_calls", &BHR_CALLS),
            ("block_has_return_us", &BHR_US),
            ("collapse_us", &COLLAPSE_US),

        ] {
            eprintln!("{:<24} {:>12}", n, v.load(Ordering::Relaxed));
        }
    }
    pub struct T(Option<std::time::Instant>, &'static AtomicU64);
    impl T {
        #[inline(always)]
        pub fn new(c: &'static AtomicU64) -> Self {
            T(on().then(std::time::Instant::now), c)
        }
    }
    impl Drop for T {
        fn drop(&mut self) {
            if let Some(s) = self.0 {
                self.1
                    .fetch_add(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
enum RejectReason {
    TargetStillReferenced,
    Variadic,
    UnsafeBody,
    UnsupportedReturnShape,
    EmptyPattern,
    LowAnchorScore,
    ShapeBudget,
}

impl RejectReason {
    fn name(self) -> &'static str {
        self.counter().trim_start_matches("reject_")
    }

    fn counter(self) -> &'static str {
        match self {
            Self::TargetStillReferenced => "reject_reassigned_binder",
            Self::Variadic => "reject_variadic",
            Self::UnsafeBody => "reject_unsafe_body",
            Self::UnsupportedReturnShape => "reject_return_shape",
            Self::EmptyPattern => "reject_empty_pattern",
            Self::LowAnchorScore => "reject_low_anchors",
            Self::ShapeBudget => "reject_shape_budget",
        }
    }
}

macro_rules! deinline_reject {
    ($reason:expr, $binder:expr, $name:expr) => {{
        if crate::telemetry::enabled() { crate::telemetry::count($reason.counter(), 1); }
        crate::reconstruction_stats::refuse_helper($binder.stable_id(), $reason.name());
        #[cfg(feature = "deinline_trace")]
        {
            let _r: RejectReason = $reason;
            eprintln!("DEINLINE_REJECT\treason={:?}\tfn={}", _r, $name);
        }
    }};
}

#[derive(PartialEq, Clone, Copy)]
enum TKind {
    Void,
    Value,
}

#[derive(PartialEq, Clone, Copy)]
enum ValueAnchor {
    AtResultDecl,
    AtPrefix,
}

struct Target {
    f_local: RcLocal,
    func_ptr: FnPtr,
    kind: TKind,
    pat: Vec<Statement>,
    pat_raw_len: usize,
    pat_spine_len: usize,
    pat_nodes: usize,
    focused: bool,
    value_anchor: ValueAnchor,
    prefix_len: usize,
    pat0_kind: std::mem::Discriminant<Statement>,
    pat0_anchor_key: Option<u64>,
    params: FxHashSet<RcLocal>,
    locals: FxHashSet<RcLocal>,
    param_order: Vec<RcLocal>,
    written_params: Vec<RcLocal>,
    unread: FxHashSet<RcLocal>,
    leading: std::cell::OnceCell<crate::evaluation_order::LeadingReads>,
    free_cells: std::cell::OnceCell<Vec<RcLocal>>,
    specializable: bool,
    specialized_floor: usize,
    truth_params: Vec<RcLocal>,
    type_tested: std::cell::OnceCell<TypeTested>,
    optional_params: Vec<RcLocal>,
    specializations: std::cell::RefCell<FxHashMap<(usize, InferredTruth), Option<std::rc::Rc<Vec<Statement>>>>>,
    through: std::cell::OnceCell<Option<Vec<Statement>>>,
    falls_off: bool,
    cps_loop_return: bool,
    loop_exit_at: Option<usize>,
    returns: Vec<RcLocal>,
    identity_params: Vec<RcLocal>,
    discarded: bool,
    assigns: bool,
    returns_parameter: Option<RcLocal>,
    single_valued: bool,
    hosted: Option<RValue>,
    returns_cell: Option<RcLocal>,
    inferred: Option<(RcLocal, InferredTruth)>,
    private_closures: FxHashSet<RcLocal>,
    orphan: Option<Option<FnPtr>>,
    earlier_body: bool,
    proto: Option<usize>,
    evidence: bool,
    hosted_only: bool,
    fold: Option<std::rc::Rc<fold::PureHelpers>>,
    fold_roots: Vec<RValue>,
    lines: Option<std::rc::Rc<Evidence>>,
    own_lines: crate::source_lines::SourceLines,
    select_truthy: Vec<RcLocal>,
    folds_truth: bool,
    captures: std::rc::Rc<crate::deinline_safety::CaptureSafety>,
    search: std::rc::Rc<crate::deinline_safety::SearchBudget>,
}

/// What line info says of the inlined copies in one de-inline run (plan
/// E1, [`evidence`]): the copies of each helper in each function, and each
/// function body's prototype, read where the scan enters the body (it is
/// locked then). Evidence only admits a helper below the floor in a
/// function, or refuses a match; unification proves every rewrite.
pub(crate) struct Evidence {
    copies: std::rc::Rc<evidence::Copies>,
    protos: std::cell::RefCell<FxHashMap<FnPtr, Option<usize>>>,
    held: FxHashMap<usize, Vec<usize>>,
}

impl Evidence {
    fn new(copies: std::rc::Rc<evidence::Copies>) -> Self {
        let mut held: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &(caller, helper) in &copies.present {
            held.entry(caller as usize).or_default().push(helper as usize);
        }
        Self { copies, protos: Default::default(), held }
    }

    fn held(&self, function: Option<FnPtr>) -> Option<&[usize]> {
        Some(self.held.get(&self.caller(function)?).map_or(&[], Vec::as_slice))
    }

    fn caller(&self, function: Option<FnPtr>) -> Option<usize> {
        match function {
            None => Some(self.copies.main),
            Some(function) => self.protos.borrow().get(&function).copied().flatten(),
        }
    }

    fn copies(&self, function: Option<FnPtr>, helper: Option<usize>) -> u32 {
        match (self.caller(function), helper) {
            (Some(caller), Some(helper)) => self.copies.copies(Some(caller), helper),
            _ => 0,
        }
    }

    fn nested_copies(&self, function: Option<FnPtr>, helper: Option<usize>) -> u32 {
        match (self.caller(function), helper) {
            (Some(caller), Some(helper)) => self.copies.nested_copies.get(&(caller as u32, helper as u32)).copied().unwrap_or(0),
            _ => 0,
        }
    }

    fn copies_at_any_depth(&self, function: Option<FnPtr>, helper: Option<usize>) -> u32 {
        self.copies(function, helper) + self.nested_copies(function, helper)
    }

    fn absent(&self, function: Option<FnPtr>, helper: Option<usize>) -> bool {
        match (self.caller(function), helper) {
            (Some(caller), Some(helper)) => !self.copies.present(Some(caller), helper),
            _ => false,
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct Bindings {
    pub(crate) params: FxHashMap<RcLocal, RValue>,
    locals: FxHashMap<RcLocal, RcLocal>,
    locals_rev: FxHashMap<RcLocal, RcLocal>,
    result: Option<RcLocal>,
    elide: Option<RcLocal>,
    assigned: bool,
    returning: bool,
    loop_exits: bool,
    elide_nil: bool,
    /// Constant-fold equations ([`MatchCtx::fold`]): a value of the
    /// pattern computed from parameters, and the literal of the site it
    /// must fold to.
    pub(crate) equations: Vec<(RValue, Literal)>,
    truth_folded: bool,
    truths: Vec<RcLocal>,
    left_out: Vec<RcLocal>,
    folded: bool,
}

impl Bindings {
    pub(crate) fn local_binding(&self, pattern: &RcLocal) -> Option<&RcLocal> {
        self.locals.get(pattern)
    }
}

/// The only target context the *expression*-level unifier (`unify_rvalue` and the
/// `unify_*` helpers it calls) actually reads: the binding-hole sets. `params` are
/// bind-once holes (each binds to one caller argument expression, and every later
/// occurrence must match it); `locals` are the callee's own declared locals,
/// matched as an injective renaming. Everything else (globals, literals, operators,
/// upvalues by `RcLocal` identity, ...) must match exactly.
///
/// Factoring this out of `Target` lets the §7 expression de-inliner
/// (`crate::expr_deinline`) reuse the exact same battle-tested structural unifier
/// (bit-exact literals, closure-arg refusal, param consistency, local injectivity)
/// without depending on the statement-only `Target` fields (`pat`, `kind`,
/// `value_anchor`, ...). The statement matcher builds one via [`Target::ctx`].
pub(crate) struct MatchCtx<'a> {
    pub(crate) params: &'a FxHashSet<RcLocal>,
    pub(crate) locals: &'a FxHashSet<RcLocal>,
    /// The module's census, when the matcher has one: it tells the outer
    /// locals no code assigns after their declaration ([`unify_closure`]).
    pub(crate) captures: Option<&'a crate::deinline_safety::CaptureSafety>,
    /// Constant-fold equations (plan E2): where a value of the pattern
    /// computed from parameters meets a literal of the site, the match
    /// records the equation ([`Bindings::equations`]) instead of failing,
    /// for its target to prove ([`resolve_equations`]), with the pure
    /// helpers its calls may fold through. `None`: a literal matches only
    /// the same literal.
    pub(crate) fold: Option<&'a fold::PureHelpers>,
    /// The statement matcher's: a parameter may be bound to a function
    /// literal, whose place it proves ([`finish_unified`]), and to the text
    /// Luau folded it into ([`text`]).
    pub(crate) statement: bool,
}

impl Target {
    fn private_closure(&self, binder: &RcLocal) -> bool {
        self.private_closures.contains(binder) && !self.returns.contains(binder)
    }

    fn ctx(&self) -> MatchCtx<'_> {
        MatchCtx {
            params: &self.params,
            locals: &self.locals,
            captures: Some(&self.captures),
            fold: self.fold.as_deref(),
            statement: true,
        }
    }

    fn leading(&self) -> &crate::evaluation_order::LeadingReads {
        self.leading.get_or_init(|| self.leading_reads_of(&self.pat))
    }

    fn leading_reads_of(&self, pat: &[Statement]) -> crate::evaluation_order::LeadingReads {
        let facts = crate::evaluation_order::Body {
            registers: &|local| self.params.contains(local) || self.locals.contains(local),
            unchanged: &|value| self.captures.unchanged_by_calls(value),
        };
        let unwritten: Vec<RcLocal> = self.param_order.iter().filter(|p| self.params.contains(*p)).cloned().collect();
        crate::evaluation_order::LeadingReads::new(pat, &unwritten, |p| count_local_reads(pat, p) == 1, &facts)
    }

    fn read_arity(&self) -> usize {
        self.param_order.iter().rposition(|param| !self.unread.contains(param)).map_or(0, |at| at + 1)
    }

    fn trailing(&self, param: &RcLocal) -> bool {
        self.param_order
            .iter()
            .position(|other| other == param)
            .is_some_and(|at| self.param_order[at + 1..].iter().all(|later| self.unread.contains(later)))
    }

    fn late(&self) -> bool {
        self.inferred.is_some()
    }

    fn waits_for_assign_phase(&self) -> bool {
        !self.evidence && (self.kind == TKind::Value || self.late())
    }

    fn free_cells(&self) -> &[RcLocal] {
        self.free_cells.get_or_init(|| {
            let mut pat_reads: FxHashSet<RcLocal> = FxHashSet::default();
            collect_reads(&self.pat, &mut pat_reads);
            let mut free_cells: Vec<RcLocal> = pat_reads
                .into_iter()
                .filter(|l| !self.params.contains(l) && !self.locals.contains(l) && self.captures.closure_written(l))
                .collect();
            free_cells.sort();
            free_cells
        })
    }
}

#[derive(Default)]
struct Progress {
    binders: FxHashSet<RcLocal>,
    bodies: FxHashSet<Option<FnPtr>>,
    contested: FxHashSet<RcLocal>,
    revisit: FxHashSet<Option<FnPtr>>,
    body_targets: FxHashMap<Option<FnPtr>, std::rc::Rc<BodyTargets>>,
    found: FxHashSet<(usize, usize, usize)>,
    rescan: Option<Rescan>,
    splices: usize,
    orphan_scopes: FxHashMap<Option<FnPtr>, Vec<usize>>,
    orphan_twins: std::rc::Rc<FxHashMap<RcLocal, usize>>,
    evidence: EvidenceRound,
    evidence_nested: Option<std::rc::Rc<FxHashSet<(u32, u32)>>>,
    lines: Option<std::rc::Rc<Evidence>>,
    by_proto: FxHashMap<usize, Vec<usize>>,
    without_proto: Vec<usize>,
    loud: Option<crate::functions::Marked>,
    aside: Option<std::rc::Rc<SetAside>>,
    moved_functions: bool,
    reordered: bool,
    probed: FxHashMap<(Option<FnPtr>, RcLocal), (usize, Option<usize>, bool)>,
    rebuilt: FxHashMap<(Option<FnPtr>, RcLocal), usize>,
}

impl Progress {
    fn probe(&mut self, function: Option<FnPtr>, hit: &Hit) {
        let counted = self.probed.entry((function, hit.f_local.clone())).or_insert((0, hit.proto, true));
        counted.0 += hit.shaped;
        counted.2 &= hit.by_lines && hit.shaped == 1;
    }

    fn none_shown(&self, function: Option<FnPtr>) -> bool {
        self.without_proto.is_empty() && self.lines.as_ref().is_some_and(|lines| lines.held(function).is_some_and(<[usize]>::is_empty))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Tried,
    Rival,
    Out,
}

struct BodyTargets {
    roles: Vec<Role>,
    keys: Option<Vec<bool>>,
    any_tried: bool,
}

impl BodyTargets {
    fn new(targets: &[Target], current_func: Option<FnPtr>, newly: &Progress) -> Self {
        let revisit = newly.revisit.contains(&current_func);
        let role = |target: &Target| match &newly.evidence {
            EvidenceRound::Off if target.evidence => Role::Out,
            EvidenceRound::Off if revisit || target.focused => Role::Tried,
            EvidenceRound::Off => Role::Rival,
            _ if !target.evidence => Role::Rival,
            EvidenceRound::Probe if copies_here(target, current_func, newly) > 0 => Role::Tried,
            EvidenceRound::Admit(admitted) if admitted.contains(&(current_func, target.f_local.clone())) => Role::Tried,
            EvidenceRound::Admit(_) if copies_here(target, current_func, newly) > 0 => Role::Rival,
            _ => Role::Out,
        };
        let mut roles = vec![Role::Out; targets.len()];
        match newly.lines.as_ref().and_then(|lines| lines.held(current_func)) {
            Some(held) => {
                for &i in held.iter().filter_map(|helper| newly.by_proto.get(helper)).flatten().chain(&newly.without_proto) {
                    roles[i] = role(&targets[i]);
                }
            }
            None => roles.iter_mut().zip(targets).for_each(|(known, target)| *known = role(target)),
        }
        let any_tried = roles.contains(&Role::Tried);
        let keys = any_tried
            .then(|| {
                let tried: Vec<usize> = (0..targets.len()).filter(|&i| roles[i] == Role::Tried).collect();
                let helpers: Vec<usize> = tried.iter().map(|&i| targets[i].func_ptr as usize).collect();
                let known = crate::reconstruction_search::priority_keys(current_func.map(|p| p as usize), &helpers)?;
                let mut keys = vec![false; targets.len()];
                tried.iter().zip(known).for_each(|(&i, key)| keys[i] = key);
                Some(keys)
            })
            .flatten();
        Self { roles, keys, any_tried }
    }

    fn of(targets: &[Target], current_func: Option<FnPtr>, newly: &mut Progress) -> std::rc::Rc<Self> {
        if let Some(body_targets) = newly.body_targets.get(&current_func) {
            return body_targets.clone();
        }
        let body_targets = std::rc::Rc::new(Self::new(targets, current_func, newly));
        newly.body_targets.insert(current_func, body_targets.clone());
        body_targets
    }

    fn prioritize(&self, active: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let with = |role: Role| active.iter().copied().filter(move |&i| self.roles[i] == role);
        let tried = match &self.keys {
            Some(keys) => with(Role::Tried).filter(|&i| keys[i]).chain(with(Role::Tried).filter(|&i| !keys[i])).collect(),
            None => with(Role::Tried).collect(),
        };
        (tried, with(Role::Rival).collect())
    }
}

struct LineFilter {
    known: Vec<bool>,
    end: Vec<usize>,
    heads: Vec<crate::source_lines::SourceLines>,
}

impl LineFilter {
    fn new(stmts: &[Statement], targets: &[Target], body_targets: &BodyTargets) -> Self {
        fn collect(node: &Statement, hulls: &mut Vec<crate::source_lines::SourceLines>) {
            let lines = statement_lines(node);
            if lines.known() {
                hulls.push(lines);
            }
            for block in nested_blocks(node) {
                for inner in &block.lock().0 {
                    collect(inner, hulls);
                }
            }
        }
        let mut hulls = Vec::new();
        let ends: Vec<usize> = stmts.iter().map(|node| { collect(node, &mut hulls); hulls.len() }).collect();
        let known = ends.iter().scan(0, |start, &end| Some(std::mem::replace(start, end) < end)).collect();
        let end = targets
            .iter()
            .zip(&body_targets.roles)
            .map(|(target, &role)| {
                if role == Role::Out || !target.own_lines.known() {
                    return usize::MAX;
                }
                hulls
                    .iter()
                    .rposition(|lines| lines.overlaps(target.own_lines))
                    .map_or(0, |at| ends.partition_point(|&end| end <= at) + 1)
            })
            .collect();
        let heads = stmts.iter().map(|node| match node {
            Statement::If(branch) if branch.node_origin.1.known() && !crate::source_lines::rebuilt(&branch.condition) =>
                crate::source_lines::condition(branch),
            Statement::Call(call) if call.is_inferred() => Default::default(),
            Statement::Assign(assign) if matches!(assign.right[..], [RValue::Table(_)]) => Default::default(),
            _ if !crate::source_lines::compound(node) && node.visit_rvalues(&mut |value| !crate::source_lines::rebuilt(value)) => statement_lines(node),
            _ => Default::default(),
        }).collect();
        Self { known, end, heads }
    }

    fn reach(&self, i: usize, own_lines: crate::source_lines::SourceLines) -> usize {
        if !own_lines.known() {
            return self.heads.len();
        }
        self.heads[i..].iter().position(|head| head.known() && !head.overlaps(own_lines)).map_or(self.heads.len(), |at| i + at)
    }

    fn rules_out(&self, i: usize, target: usize, own_lines: crate::source_lines::SourceLines) -> bool {
        self.known[i] && (i >= self.end[target] || self.heads[i].known() && own_lines.known() && !self.heads[i].overlaps(own_lines))
    }
}

fn statement_lines(node: &Statement) -> crate::source_lines::SourceLines {
    if !crate::source_lines::compound(node) {
        return crate::source_lines::statement(node);
    }
    let mut lines = crate::source_lines::SourceLines::default();
    node.visit_rvalues(&mut |item| {
        lines.merge(crate::source_lines::value(item));
        true
    });
    lines
}

fn copies_here(target: &Target, current_func: Option<FnPtr>, newly: &Progress) -> u32 {
    match &newly.lines {
        Some(lines) if target.fold.is_none()
            || target.folds_truth
            || target.proto.zip(lines.caller(current_func)).is_some_and(|(proto, caller)| lines.copies.constants_in_copies(Some(caller), proto)) =>
        {
            match &newly.evidence_nested {
                None => lines.copies(current_func, target.proto),
                Some(pending) if lines.caller(current_func).zip(target.proto)
                    .is_some_and(|(caller, helper)| pending.contains(&(caller as u32, helper as u32))) =>
                {
                    lines.copies_at_any_depth(current_func, target.proto)
                }
                Some(_) => 0,
            }
        }
        _ => 0,
    }
}

#[derive(Default, Clone)]
enum EvidenceRound {
    #[default]
    Off,
    Probe,
    Admit(std::rc::Rc<FxHashSet<(Option<FnPtr>, RcLocal)>>),
}

fn admitted_pairs(progress: &Progress) -> FxHashSet<(Option<FnPtr>, RcLocal)> {
    let Some(lines) = &progress.lines else { return FxHashSet::default() };
    let pairs: Vec<_> = progress.probed.iter().collect();
    let counts: Vec<evidence::Probed> = pairs
        .iter()
        .map(|&(key, &(hits, proto, by_lines))| {
            let caller = lines.caller(key.0);
            evidence::Probed {
                caller,
                helper: proto,
                hits,
                rebuilt: progress.rebuilt.get(key).copied().unwrap_or(0),
                folded_left: proto.map_or(0, |helper| evidence::folded_left(&lines.copies, caller, helper)),
                by_lines,
            }
        })
        .collect();
    let admit = evidence::admitted(&lines.copies, &counts);
    let mut admitted = FxHashSet::default();
    for (((function, binder), _), (count, admit)) in pairs.into_iter().zip(counts.iter().zip(admit)) {
        let (copies, nested) = match (count.caller, count.helper) {
            (Some(caller), Some(helper)) => (
                lines.copies.copies(Some(caller), helper) as usize,
                lines.copies.nested_copies.get(&(caller as u32, helper as u32)).copied().unwrap_or(0),
            ),
            _ => (0, 0),
        };
        let agrees = count.hits > 0
            && count.folded_left == 0
            && count.caller.zip(count.helper).is_some_and(|(caller, helper)| evidence::counts_agree(&lines.copies, caller, helper, count.hits + count.rebuilt));
        crate::telemetry::count(if agrees { "evidence_admitted_pairs" } else { "evidence_refused_pairs" }, 1);
        if !agrees {
            crate::reconstruction_stats::refuse_site("evidence_count_mismatch");
        }
        if crate::env_flag!("MEDAL_TRACE_EVIDENCE") {
            eprintln!(
                "EVIDENCE caller=p{:?} helper={} proto=p{:?} hits={} rebuilt={} copies={copies}+{nested} folded_left={} admit={admit}",
                count.caller, binder, count.helper, count.hits, count.rebuilt, count.folded_left
            );
        }
        if admit {
            admitted.insert((*function, binder.clone()));
        }
    }
    admitted
}

/// The calls of the helpers bound to `binders` that a de-inliner rebuilt in
/// `stmts`, nested blocks and function bodies aside, added to `out` under
/// `function`.
pub(crate) fn count_rebuilt_calls(
    stmts: &[Statement],
    binders: &FxHashSet<RcLocal>,
    function: Option<FnPtr>,
    out: &mut FxHashMap<(Option<FnPtr>, RcLocal), usize>,
) {
    fn visit(value: &RValue, binders: &FxHashSet<RcLocal>, function: Option<FnPtr>, out: &mut FxHashMap<(Option<FnPtr>, RcLocal), usize>) {
        if let RValue::Call(call) | RValue::Select(Select::Call(call)) = value
            && call.rebuilt.is_some()
            && let RValue::Local(callee) = call.value.as_ref()
            && binders.contains(callee)
        {
            *out.entry((function, callee.clone())).or_default() += 1;
        }
        if matches!(value, RValue::Closure(_)) {
            return;
        }
        value.visit_rvalues(&mut |child| {
            visit(child, binders, function, out);
            true
        });
    }
    for statement in stmts {
        if let Statement::Call(call) = statement
            && call.rebuilt.is_some()
            && let RValue::Local(callee) = call.value.as_ref()
            && binders.contains(callee)
        {
            *out.entry((function, callee.clone())).or_default() += 1;
        }
        visit_stmt_rvalues(statement, &mut |value| {
            visit(value, binders, function, out);
            true
        });
    }
}

fn nested_pending(body: &Block, lines: &Evidence, targets: &[Target]) -> FxHashSet<(u32, u32)> {
    type Rebuilt = FxHashMap<(Option<FnPtr>, RcLocal), usize>;
    fn closures(value: &RValue, binders: &FxHashSet<RcLocal>, rebuilt: &mut Rebuilt) {
        if let RValue::Closure(closure) = value {
            walk(&closure.function.0.lock().body.0, Some(Arc::as_ptr(&closure.function.0)), binders, rebuilt);
            return;
        }
        value.visit_rvalues(&mut |child| {
            closures(child, binders, rebuilt);
            true
        });
    }
    fn walk(stmts: &[Statement], function: Option<FnPtr>, binders: &FxHashSet<RcLocal>, rebuilt: &mut Rebuilt) {
        count_rebuilt_calls(stmts, binders, function, rebuilt);
        for statement in stmts {
            for block in nested_blocks(statement) {
                walk(&block.lock().0, function, binders, rebuilt);
            }
            visit_stmt_rvalues(statement, &mut |value| {
                closures(value, binders, rebuilt);
                true
            });
        }
    }
    let copies = &lines.copies;
    let evidence: FxHashSet<u32> = targets.iter().filter(|target| target.evidence).filter_map(|target| target.proto).map(|proto| proto as u32).collect();
    let candidates: Vec<(u32, u32, u32)> = copies.nested.iter().copied().filter(|(_, _, inner)| evidence.contains(inner)).collect();
    if candidates.is_empty() {
        return FxHashSet::default();
    }
    let target_of: FxHashMap<u32, &Target> = targets.iter().filter_map(|target| Some((target.proto? as u32, target))).collect();
    let candidates: Vec<(u32, u32, u32)> = candidates.into_iter().filter(|(_, outer, inner)| {
        target_of.get(outer).zip(target_of.get(inner)).is_some_and(|(outer, inner)| block_reads_local(&outer.pat, &inner.f_local))
    }).collect();
    let binders: FxHashSet<RcLocal> = candidates.iter().filter_map(|(_, outer, _)| target_of.get(outer).map(|target| target.f_local.clone())).collect();
    let mut rebuilt = FxHashMap::default();
    walk(&body.0, None, &binders, &mut rebuilt);
    let function_of: FxHashMap<u32, Option<FnPtr>> = lines.protos.borrow().iter()
        .filter_map(|(&function, proto)| Some((proto.as_ref().copied()? as u32, Some(function))))
        .chain(std::iter::once((copies.main as u32, None)))
        .collect();
    candidates.into_iter().filter(|&(caller, outer, _)| {
        let binder = &target_of[&outer].f_local;
        let Some(&function) = function_of.get(&caller) else { return true };
        let left = copies.copies(Some(caller as usize), outer as usize)
            + copies.nested_copies.get(&(caller, outer)).copied().unwrap_or(0);
        rebuilt.get(&(function, binder.clone())).copied().unwrap_or(0) < left as usize
    }).map(|(caller, _, inner)| (caller, inner)).collect()
}

fn wrapped_callee(pattern: &[Statement]) -> Option<&RcLocal> {
    let call = match pattern {
        [Statement::Call(call)] => call,
        [Statement::Return(ret)] => match ret.values.as_slice() {
            [RValue::Call(call)] | [RValue::Select(Select::Call(call))] => call,
            _ => return None,
        },
        _ => return None,
    };
    match call.value.as_ref() {
        RValue::Local(callee) => Some(callee),
        _ => None,
    }
}

fn holds_rebuilt_call(stmts: &[Statement], callee: &RcLocal) -> bool {
    let binders = FxHashSet::from_iter([callee.clone()]);
    let mut out = FxHashMap::default();
    count_rebuilt_calls(stmts, &binders, None, &mut out);
    !out.is_empty() || stmts.iter().any(|statement| {
        let mut found = false;
        for block in nested_blocks(statement) {
            found |= holds_rebuilt_call(&block.lock().0, callee);
        }
        found
    })
}

fn written_elsewhere(window: &[Statement], helper: crate::source_lines::SourceLines) -> bool {
    use crate::source_lines::SourceLines;
    fn walk(stmts: &[Statement], helper: SourceLines, known: &mut bool) -> bool {
        stmts.iter().any(|node| {
            let lines = statement_lines(node);
            *known |= lines.known();
            lines.overlaps(helper) || nested_blocks(node).iter().any(|block| walk(&block.lock().0, helper, known))
        })
    }
    let mut known = false;
    helper.known() && !walk(window, helper, &mut known) && known
}

fn on_helper_lines(window: &[Statement], helper: crate::source_lines::SourceLines) -> bool {
    let mut known = window.iter().map(statement_lines).filter(|lines| lines.known()).peekable();
    known.peek().is_some() && known.all(|lines| lines.overlaps(helper))
}

fn unfold_helper_entry_stores(body: &mut Block) -> FxHashMap<RcLocal, FxHashSet<Vec<u8>>> {
    let keys = helper_entry_keys(body);
    let mut unfolded = FxHashMap::default();
    if keys.is_empty() {
        return unfolded;
    }
    fn unfold(stmts: &mut Vec<Statement>, keys: &FxHashSet<Vec<u8>>, unfolded: &mut FxHashMap<RcLocal, FxHashSet<Vec<u8>>>) {
        let mut index = 0;
        while index < stmts.len() {
            if let Statement::Assign(declaration) = &mut stmts[index]
                && declaration.prefix
                && let [LValue::Local(object)] = declaration.left.as_slice()
                && let [RValue::Table(table)] = declaration.right.as_mut_slice()
            {
                let object = object.clone();
                let kept = table.0.len()
                    - table.0.iter().rev().take_while(|(key, _)| matches!(key, Some(RValue::Literal(Literal::String(key))) if keys.contains(key))).count();
                let stores: Vec<Statement> = table.0.split_off(kept).into_iter().map(|(key, value)| {
                    if let Some(RValue::Literal(Literal::String(key))) = &key {
                        unfolded.entry(object.clone()).or_insert_with(FxHashSet::default).insert(key.clone());
                    }
                    Assign::new(vec![LValue::Index(crate::Index::new(RValue::Local(object.clone()), key.unwrap()))], vec![value]).into()
                }).collect();
                let after = index + 1;
                index += stores.len();
                stmts.splice(after..after, stores);
            }
            for block in nested_blocks(&stmts[index]) {
                unfold(&mut block.lock().0, keys, unfolded);
            }
            stmts[index].traverse_rvalues(&mut |value| {
                if let RValue::Closure(closure) = value {
                    unfold(&mut closure.function.0.lock().body.0, keys, unfolded);
                }
            });
            index += 1;
        }
    }
    unfold(&mut body.0, &keys, &mut unfolded);
    unfolded
}

fn helper_entry_keys(body: &Block) -> FxHashSet<Vec<u8>> {
    let field_store = |statement: &Statement| match statement {
        Statement::Assign(store) if !store.prefix && store.left.len() == 1 && store.right.len() == 1 => match &store.left[0] {
            LValue::Index(index) => match (index.left.as_ref(), index.right.as_ref()) {
                (RValue::Local(base), RValue::Literal(Literal::String(key))) => Some((base.clone(), key.clone())),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    let mut keys: FxHashSet<Vec<u8>> = FxHashSet::default();
    crate::functions::each_creating(body, |body, _| {
        body.any_statement(&mut |statement| {
            if let Statement::Assign(declaration) = statement
                && declaration.prefix
                && let [RValue::Closure(closure)] = declaration.right.as_slice()
            {
                let function = closure.function.0.lock();
                let mut leading = function.body.0.iter().map_while(|statement| field_store(statement));
                if let Some((base, key)) = leading.next()
                    && function.parameters.contains(&base)
                {
                    keys.insert(key);
                    keys.extend(leading.take_while(|(other, _)| *other == base).map(|(_, key)| key));
                }
            }
            false
        });
    });
    keys
}

fn refold_entry_stores(stmts: &mut Vec<Statement>, unfolded: &FxHashMap<RcLocal, FxHashSet<Vec<u8>>>) {
    let mut index = 0;
    while index < stmts.len() {
        if let Statement::Assign(declaration) = &stmts[index]
            && declaration.prefix
            && let [LValue::Local(object)] = declaration.left.as_slice()
            && let [RValue::Table(_)] = declaration.right.as_slice()
            && let Some(keys) = unfolded.get(object)
        {
            let object = object.clone();
            while let Some(Statement::Assign(store)) = stmts.get(index + 1)
                && !store.prefix
                && let ([LValue::Index(target)], [_]) = (store.left.as_slice(), store.right.as_slice())
                && matches!(target.left.as_ref(), RValue::Local(base) if *base == object)
                && matches!(target.right.as_ref(), RValue::Literal(Literal::String(key)) if keys.contains(key))
            {
                let Statement::Assign(store) = stmts.remove(index + 1) else { unreachable!() };
                let Some(LValue::Index(target)) = store.left.into_iter().next() else { unreachable!() };
                let Statement::Assign(declaration) = &mut stmts[index] else { unreachable!() };
                let RValue::Table(table) = &mut declaration.right[0] else { unreachable!() };
                table.0.push((Some(*target.right), store.right.into_iter().next().unwrap()));
            }
        }
        for block in nested_blocks(&stmts[index]) {
            refold_entry_stores(&mut block.lock().0, unfolded);
        }
        stmts[index].traverse_rvalues(&mut |value| {
            if let RValue::Closure(closure) = value {
                refold_entry_stores(&mut closure.function.0.lock().body.0, unfolded);
            }
        });
        index += 1;
    }
}

fn nested_blocks(statement: &Statement) -> Vec<Arc<Mutex<Block>>> {
    match statement {
        Statement::If(branch) => vec![branch.then_block.clone(), branch.else_block.clone()],
        Statement::While(node) => vec![node.block.clone()],
        Statement::Repeat(node) => vec![node.block.clone()],
        Statement::NumericFor(node) => vec![node.block.clone()],
        Statement::GenericFor(node) => vec![node.block.clone()],
        _ => Vec::new(),
    }
}

struct Orphan {
    binder: RcLocal,
    function: Arc<Mutex<Function>>,
    scope: Option<FnPtr>,
    scope_function: Option<Arc<Mutex<Function>>>,
    twin: usize,
}

fn collect_orphans(body: &Block, chunk: &[(RcLocal, Closure)], nested: bool) -> Vec<Orphan> {
    fn walk(stmts: &[Statement], out: &mut Vec<(Orphan, Closure)>) {
        for statement in stmts {
            statement.traverse_rvalues_ref(&mut |value| {
                if let RValue::Closure(closure) = value {
                    let function = closure.function.0.lock();
                    for (index, (binder, orphan)) in function.orphans.iter().enumerate() {
                        if function.orphans[..index].iter().any(|(_, earlier)| twins(earlier, orphan))
                            || !captures_in_scope(orphan, &function.body.0, &|local| {
                                function.parameters.contains(local)
                                    || closure.upvalues.iter().any(|(Upvalue::Copy(outer) | Upvalue::Ref(outer))| outer == local)
                            })
                        {
                            continue;
                        }
                        out.push((
                            Orphan {
                                binder: binder.clone(),
                                function: orphan.function.0.clone(),
                                scope: Some(Arc::as_ptr(&closure.function.0)),
                                scope_function: Some(closure.function.0.clone()),
                                twin: 0,
                            },
                            orphan.clone(),
                        ));
                    }
                    walk(&function.body.0, out);
                }
            });
            match statement {
                Statement::If(branch) => {
                    walk(&branch.then_block.lock().0, out);
                    walk(&branch.else_block.lock().0, out);
                }
                Statement::While(node) => walk(&node.block.lock().0, out),
                Statement::Repeat(node) => walk(&node.block.lock().0, out),
                Statement::NumericFor(node) => walk(&node.block.lock().0, out),
                Statement::GenericFor(node) => walk(&node.block.lock().0, out),
                _ => {}
            }
        }
    }
    let mut found: Vec<(Orphan, Closure)> = chunk
        .iter()
        .enumerate()
        .filter(|&(index, (_, closure))| {
            !chunk[..index].iter().any(|(_, earlier)| twins(earlier, closure)) && captures_in_scope(closure, &body.0, &|_| false)
        })
        .map(|(_, (binder, closure))| {
            let orphan = Orphan { binder: binder.clone(), function: closure.function.0.clone(), scope: None, scope_function: None, twin: 0 };
            (orphan, closure.clone())
        })
        .collect();
    if nested {
        walk(&body.0, &mut found);
    }
    let captured = |literal: &Closure| literal.upvalues.iter().map(|(Upvalue::Copy(local) | Upvalue::Ref(local))| local.clone()).collect::<Vec<_>>();
    let mut classes: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for index in 0..found.len() {
        let literal = &found[index].1;
        let proto = literal.function.0.lock().bytecode_proto_id;
        let first = proto
            .and_then(|proto| classes.get(&proto))
            .and_then(|class| class.iter().copied().find(|&first| captured(&found[first].1) == captured(literal)));
        found[index].0.twin = first.unwrap_or_else(|| {
            if let Some(proto) = proto {
                classes.entry(proto).or_default().push(index);
            }
            index
        });
    }
    found.into_iter().map(|(orphan, _)| orphan).collect()
}

fn captures_in_scope(orphan: &Closure, body: &[Statement], given: &dyn Fn(&RcLocal) -> bool) -> bool {
    orphan.upvalues.iter().all(|upvalue| {
        let (Upvalue::Copy(local) | Upvalue::Ref(local)) = upvalue;
        let declares = |statement: &&Statement| matches!(statement, Statement::Assign(assign)
            if assign.prefix && assign.left.iter().any(|left| left.as_local() == Some(local)));
        (given(local) || body.iter().any(|statement| declares(&statement)))
            && (matches!(upvalue, Upvalue::Ref(_)) || {
                let mut written = FxHashSet::default();
                body.iter().filter(|statement| !declares(statement))
                    .for_each(|statement| collect_written(std::slice::from_ref(statement), &mut written));
                !written.contains(local)
            })
    })
}

fn twins(a: &Closure, b: &Closure) -> bool {
    a.upvalues == b.upvalues
        && (Arc::ptr_eq(&a.function.0, &b.function.0) || {
            let proto = a.function.0.lock().bytecode_proto_id;
            proto.is_some() && proto == b.function.0.lock().bytecode_proto_id
        })
}

fn materialize_orphans(body: &mut Block, chunk: &mut Vec<(RcLocal, Closure)>, orphans: &[Orphan], used: &FxHashSet<RcLocal>) -> bool {
    let mut materialized = false;
    for orphan in orphans.iter().filter(|orphan| used.contains(&orphan.binder)) {
        let mut scope_function = orphan.scope_function.as_ref().map(|function| function.lock());
        let (stmts, table) = match &mut scope_function {
            Some(function) => {
                let function = &mut **function;
                (&mut function.body.0, &mut function.orphans)
            }
            None => (&mut body.0, &mut *chunk),
        };
        let Some(at) = table.iter().position(|(binder, _)| *binder == orphan.binder) else { continue };
        let (binder, closure) = table.remove(at);
        let reads = count_local_reads(stmts, &binder);
        if reads == 0 {
            table.insert(at, (binder, closure));
            continue;
        }
        let literals: Vec<Closure> = std::iter::once(closure.clone())
            .chain(table.iter().filter(|(_, other)| twins(other, &closure)).map(|(_, twin)| twin.clone()))
            .collect();
        materialized = true;
        if reads <= literals.len()
            && literals[..reads].iter().all(|literal| stmts.iter_mut().any(|statement| pass_as_argument(statement, &binder, literal)))
        {
            table.retain(|(_, other)| !twins(other, &closure));
            continue;
        }
        let Some(first) = stmts.iter().position(|statement| count_local_reads(std::slice::from_ref(statement), &binder) > 0) else {
            continue;
        };
        let mut declaration = Assign::new(vec![LValue::Local(binder)], vec![RValue::Closure(closure)]);
        declaration.prefix = true;
        stmts.insert(first, declaration.into());
    }
    materialized
}

fn pass_as_argument(statement: &mut Statement, binder: &RcLocal, closure: &Closure) -> bool {
    fn in_value(value: &mut RValue, binder: &RcLocal, closure: &Closure) -> bool {
        if let RValue::Closure(_) = value {
            return false;
        }
        if let RValue::Call(call) | RValue::Select(Select::Call(call)) = value {
            for argument in &mut call.arguments {
                if matches!(argument, RValue::Local(read) if read == binder) {
                    *argument = RValue::Closure(closure.clone());
                    return true;
                }
            }
        }
        let mut done = false;
        value.visit_rvalues_mut(&mut |child| {
            done = in_value(child, binder, closure);
            !done
        });
        done
    }
    let mut done = false;
    statement.visit_rvalues_mut(&mut |value| {
        done = in_value(value, binder, closure);
        !done
    });
    if !done {
        for block in nested_blocks(statement) {
            for inner in block.lock().0.iter_mut() {
                if pass_as_argument(inner, binder, closure) {
                    return true;
                }
            }
        }
    }
    done
}

struct Rescan {
    tried: Vec<bool>,
    with_closure: Vec<bool>,
    everywhere: FxHashSet<Option<FnPtr>>,
    found: FxHashSet<(usize, usize, usize)>,
}

pub fn deinline(body: &mut Block) {
    deinline_orphans_in(body, &mut Vec::new(), false);
}

/// [`deinline`] with the chunk's orphans ([`Orphan`]); nested functions
/// hold theirs.
pub fn deinline_with_orphans(body: &mut Block, chunk_orphans: &mut Vec<(RcLocal, Closure)>) {
    deinline_orphans_in(body, chunk_orphans, true);
}

fn normalize_stable_capture_snapshots(body: &mut Block, captures: &crate::deinline_safety::CaptureSafety) -> bool {
    if !captures.unique_function_bodies() || !crate::functions::any(body, |body| stable_snapshot(&body.0, captures)) {
        return false;
    }
    let usage = crate::inline_temps::collect_usage(body);
    let mut aliases = FxHashMap::default();
    fn walk(body: &mut Block, captures: &crate::deinline_safety::CaptureSafety,
        usage: &crate::inline_temps::Usages, aliases: &mut FxHashMap<RcLocal, RcLocal>,
        visited: &mut FxHashSet<FnPtr>) -> bool {
        body.0.retain(|statement| {
            let Statement::Assign(assign) = statement else { return true };
            let ([LValue::Local(snapshot)], [RValue::Local(source)]) =
                (assign.left.as_slice(), assign.right.as_slice()) else { return true };
            if !snapshot_declaration(assign, snapshot, source)
                || !captures.uncaptured(snapshot) || captures.uncaptured(source)
                || !captures.never_reassigned(source)
                || !usage.get(snapshot).is_some_and(|u| u.writes == 1 && u.reads == 1 && !u.captured)
                || !usage.get(source).is_some_and(|u| u.writes <= 1)
            { return true; }
            aliases.insert(snapshot.clone(), source.clone());
            false
        });
        let mut changed = false;
        let mut at = 0;
        while at + 1 < body.len() {
            let argument = (|| {
                let (snapshot, value, argument) = leading_scalar_snapshot(&body.0[at..])?;
                let RValue::Closure(closure) = value else { return None };
                if !captures.uncaptured(snapshot) || !captures.never_reassigned(snapshot)
                    || !usage.get(snapshot).is_some_and(|u| u.writes == 1 && u.reads == 1 && !u.captured)
                    || closure.upvalues.iter().any(|capture| {
                        let (Upvalue::Copy(local) | Upvalue::Ref(local)) = capture;
                        local == snapshot || !captures.never_reassigned(local)
                    })
                { return None; }
                let function = closure.function.lock();
                if function.name.is_some() || function.retain_for_reconstruction || function.inlined_by_compiler {
                    return None;
                }
                drop(function);
                let mutable = |local: &RcLocal| !captures.never_reassigned(local);
                crate::evaluation_order::can_sink_with_summary(&body[at + 1], snapshot, value,
                    &mutable, &|_| false, crate::effects::summarize(value, &mutable)).then_some(argument)
            })();
            if let Some(argument) = argument {
                let Statement::Assign(mut declaration) = std::mem::replace(&mut body[at], Statement::Empty(crate::Empty {}))
                    else { unreachable!() };
                let Statement::Call(call) = &mut body[at + 1] else { unreachable!() };
                call.arguments[argument] = declaration.right.pop().unwrap();
                crate::node_origins::inlined(&mut call.arguments[argument]);
                changed = true;
            }
            at += 1;
        }
        if changed { body.0.retain(|statement| !matches!(statement, Statement::Empty(_))); }
        for statement in &mut body.0 {
            crate::inline_temps::collect_closures_in_statement(statement, &mut |closure| {
                if visited.insert(Arc::as_ptr(&closure.function.0)) {
                    changed |= walk(&mut closure.function.lock().body, captures, usage, aliases, visited);
                }
            });
            for nested in nested_blocks(statement) {
                changed |= walk(&mut nested.lock(), captures, usage, aliases, visited);
            }
        }
        changed
    }
    let changed = walk(body, captures, &usage, &mut aliases, &mut FxHashSet::default());
    if aliases.is_empty() { return changed; }
    crate::replace_locals::replace_locals(body, &aliases);
    true
}

/// [`deinline_with_orphans`], where `nested` says whether a function of
/// the chunk may hold orphans of its own (else none is looked for).
pub fn deinline_orphans_in(body: &mut Block, chunk_orphans: &mut Vec<(RcLocal, Closure)>, nested: bool) {
    while deinline_orphans_in_with_literal_numbers(body, chunk_orphans, nested, false).again {}
}

#[derive(Default)]
pub struct Run {
    /// A function literal kept aside went back into the tree: its body is
    /// scanned as any function's on the next run, with the helpers in scope
    /// where it now stands.
    pub again: bool,
    /// The tree is not what it was.
    pub changed: bool,
}

/// `literal_numbers` requires number constants to retain their literal spelling,
/// rather than becoming optional environment reads such as `math.pi`.
///
pub fn deinline_orphans_in_with_literal_numbers(body: &mut Block, chunk_orphans: &mut Vec<(RcLocal, Closure)>,
    nested: bool, literal_numbers: bool) -> Run {
    let orphans = if nested || !chunk_orphans.is_empty() { collect_orphans(body, chunk_orphans, nested) } else { Vec::new() };
    let copies = evidence::current();
    let tidy = Tidy::of(body, literal_numbers);
    let shown = copies.as_ref().and_then(|copies| shown_helpers(body, chunk_orphans, copies));
    if orphans.is_empty()
        && !tidy.snapshots
        && !tidy.imports
        && let (Some(copies), Some(shown)) = (&copies, &shown)
        && copies.constant_copies.is_empty()
        && !crate::functions::any(body, |body| declares_any(body, shown))
        && !(tidy.stores && !helper_entry_keys(body).is_empty())
    {
        crate::telemetry::count("skipped_without_targets", 1);
        return Run::default();
    }
    if !any_structural_target(body, copies.as_deref()) && orphans.is_empty() {
        crate::telemetry::count("skipped_without_targets", 1);
        return Run::default();
    }
    let kept = std::rc::Rc::new(kept_constants::take(body));
    let run = deinline_targets(body, chunk_orphans, orphans, copies, tidy, shown, literal_numbers, &kept);
    kept_constants::restore(body, &kept);
    run
}

#[allow(clippy::too_many_arguments)]
fn deinline_targets(body: &mut Block, chunk_orphans: &mut Vec<(RcLocal, Closure)>, orphans: Vec<Orphan>,
    copies: Option<std::rc::Rc<evidence::Copies>>, tidy: Tidy, shown: Option<FxHashSet<usize>>, literal_numbers: bool,
    kept: &std::rc::Rc<kept_constants::Kept>) -> Run {
    let census = |body: &Block| crate::deinline_safety::CaptureSafety::new(body)
        .with_literal_numbers(literal_numbers).with_kept_constants(kept.clone());
    let mut captures = census(body);
    if !captures.complete() || captures.dynamic_environment() || captures.call_frames_untracked() {
        crate::telemetry::count("skipped_without_targets", 1);
        return Run::default();
    }
    let (mut normalized, mut folded) = (false, false);
    if orphans.is_empty() {
        normalized = tidy.snapshots && normalize_stable_capture_snapshots(body, &captures);
        if normalized {
            crate::functions::refresh(body);
            captures = census(body);
        }
        folded = (normalized || tidy.imports) && crate::fold_import_callees::fold_literal_number_import_callees(body, &captures);
        if folded {
            captures = census(body);
        }
    }
    let unfolded = if orphans.is_empty() { unfold_helper_entry_stores(body) } else { FxHashMap::default() };
    if !unfolded.is_empty() {
        captures = census(body);
    }
    let _sharing = crate::literal_sharing::enter(body, chunk_orphans, kept);
    let mut single_valued: FxHashSet<RcLocal> = FxHashSet::default();
    let mut declarations: Vec<(RcLocal, Arc<Mutex<Function>>)> = Vec::new();
    crate::functions::each_declared(body, |binder, function| {
        if returns_exactly_one(&function.lock().body.0) {
            single_valued.insert(binder.clone());
        }
        declarations.push((binder.clone(), function.clone()));
    });
    for orphan in &orphans {
        if returns_exactly_one(&orphan.function.lock().body.0) {
            single_valued.insert(orphan.binder.clone());
        }
    }
    let single_valued = std::rc::Rc::new(single_valued);
    let orphan_twins = std::rc::Rc::new(orphans.iter().map(|orphan| (orphan.binder.clone(), orphan.twin)).collect::<FxHashMap<_, _>>());
    let mut initial_captures = Some(std::rc::Rc::new(captures));
    let search = std::rc::Rc::new(crate::deinline_safety::SearchBudget::default());
    let lines = copies.map(|copies| std::rc::Rc::new(Evidence::new(copies)));
    if let Some(lines) = &lines {
        crate::functions::any_function(body, |function, body| {
            lines.protos.borrow_mut().insert(Arc::as_ptr(&function.0), body.bytecode_proto_id);
            false
        });
    }
    let evidence_search = std::rc::Rc::new(crate::deinline_safety::SearchBudget::default());
    let mut evidence_round = EvidenceRound::Off;
    let mut evidence_nested: Option<std::rc::Rc<FxHashSet<(u32, u32)>>> = None;
    let mut converted: FxHashSet<RcLocal> = FxHashSet::default();
    let write_counts;
    {
        let _span = crate::telemetry::Span::new("D_WRITE_CENSUS");
        write_counts = crate::expr_deinline::chunk_write_counts(body);
        crate::telemetry::count("bindings", write_counts.len() as u64);
    }
    let pure = lines.as_ref().map(|_| std::rc::Rc::new(fold::PureHelpers::of(&declarations, &write_counts)));
    let shown = shown.filter(|_| declarations.len() + orphans.len() <= HELPER_LIMIT);
    let mut previous: Option<Progress> = None;
    let mut assign_phase = false;
    let mut entering_assign_phase = false;
    let mut constant_copies_done = false;
    let mut unchanged_targets: Option<Vec<Target>> = None;
    let mut rescan: Option<Rescan> = None;
    let mut current_captures: Option<std::rc::Rc<crate::deinline_safety::CaptureSafety>> = None;
    let mut helper_cache = HelperCache::default();
    let mut last_targets: Option<Vec<Target>> = None;
    let mut aside = std::rc::Rc::new(SetAside::default());
    let mut rounds = 64;
    let mut reordered = false;
    while rounds > 0 {
        rounds -= 1;
        dprof::inc(&dprof::ITERATIONS, 1);
        crate::telemetry::count("iterations", 1);
        let targets = {
            let _t = dprof::T::new(&dprof::COLLECT_TARGETS_US);
            let _span = crate::telemetry::Span::new("D_COLLECT_TARGETS");
            let mut targets = match unchanged_targets.take() {
                Some(targets) => {
                    let tried = targets.iter().map(|target| !target.late() || target.assigns).collect();
                    let with_closure = targets.iter().map(|target| block_has_closure(&target.pat)).collect();
                    rescan = previous.as_mut().map(|previous| Rescan {
                        tried,
                        with_closure,
                        everywhere: previous.revisit.clone(),
                        found: std::mem::take(&mut previous.found),
                    });
                    targets
                }
                None => {
                    let captures = initial_captures.take().unwrap_or_else(|| {
                        let _span = crate::telemetry::Span::new("D_ROUND_CENSUS");
                        std::rc::Rc::new(census(body))
                    });
                    current_captures = Some(captures.clone());
                    if let Some(last) = last_targets.take() {
                        helper_cache.keep_targets(last);
                    }
                    let facts = HelperFacts { single_valued: single_valued.clone(), captures, lines: lines.clone(), pure: pure.clone() };
                    let (mut targets, helpers) = collect_targets(body, &write_counts, &facts, shown.as_ref(), &orphans, &mut helper_cache);
                    aside = std::rc::Rc::new(SetAside { helpers, facts: Some(facts), accepted: Default::default() });
                    crate::telemetry::count("accepted_targets", targets.len() as u64);
                    let helpers = |evidence: bool| {
                        targets
                            .iter()
                            .filter(|target| {
                                target.evidence == evidence
                                    && !target.discarded
                                    && !target.hosted_only
                                    && target.inferred.is_none()
                                    && target.fold.is_none()
                                    && !target.earlier_body
                            })
                            .count()
                    };
                    if helpers(false) > HELPER_LIMIT {
                        crate::telemetry::count("target_budget_exhausted", 1);
                        break;
                    }
                    if helpers(true) > HELPER_LIMIT {
                        crate::telemetry::count("evidence_target_budget_exhausted", 1);
                        targets.retain(|target| !target.evidence);
                    }
                    targets
                }
            };
            let evidence_on = !matches!(evidence_round, EvidenceRound::Off);
            for target in &mut targets {
                target.search = if evidence_on { evidence_search.clone() } else { search.clone() };
                target.assigns = assign_phase || evidence_on;
                if entering_assign_phase {
                    target.focused = target.kind == TKind::Value || target.late();
                } else if let Some(previous) = &previous {
                    target.focused = target.cps_loop_return
                        || previous.contested.contains(&target.f_local)
                        || previous.bodies.contains(&Some(target.func_ptr))
                        || previous.binders.iter().any(|binder| block_reads_local(&target.pat, binder));
                }
            }
            targets
        };
        if targets.is_empty() && (lines.as_ref().is_none_or(|lines| lines.copies.constant_copies.is_empty()) || !aside.any_accepted()) {
            break;
        }
        let mut decl_map: FxHashMap<RcLocal, std::ops::Range<usize>> = FxHashMap::default();
        for (idx, t) in targets.iter().enumerate() {
            decl_map.entry(t.f_local.clone()).and_modify(|range| range.end = idx + 1).or_insert(idx..idx + 1);
        }
        let rescan = rescan.take().filter(|_| matches!(evidence_round, EvidenceRound::Off));
        let mut newly = Progress {
            revisit: previous.as_ref().map(|previous| previous.bodies.clone()).unwrap_or_default(),
            rescan,
            evidence: evidence_round.clone(),
            evidence_nested: evidence_nested.clone(),
            lines: lines.clone(),
            orphan_twins: orphan_twins.clone(),
            aside: Some(aside.clone()),
            ..Progress::default()
        };
        for (index, target) in targets.iter().enumerate() {
            if let Some(scope) = target.orphan {
                newly.orphan_scopes.entry(scope).or_default().push(index);
            }
            match target.proto {
                Some(proto) => newly.by_proto.entry(proto).or_default().push(index),
                None => newly.without_proto.push(index),
            }
        }
        newly.loud = crate::functions::unshared(body).then(|| crate::functions::marked_functions(body, |function| {
            let current_func = function.map(|(handle, _)| Arc::as_ptr(&handle.0));
            function.is_some_and(|(_, function)| !function.orphans.is_empty())
                || !newly.none_shown(current_func) && BodyTargets::of(&targets, current_func, &mut newly).any_tried
        }));
        let chunk_orphans_active = newly.orphan_scopes.get(&None).cloned().unwrap_or_default();
        {
            let _span = crate::telemetry::Span::new("D_SCAN");
            let _round = crate::telemetry::Span::new(match (&evidence_round, assign_phase) {
                (EvidenceRound::Probe, _) => "D_SCAN_PROBE",
                (EvidenceRound::Admit(_), _) => "D_SCAN_ADMIT",
                (EvidenceRound::Off, true) => "D_SCAN_ASSIGN",
                (EvidenceRound::Off, false) => "D_SCAN_PLAIN",
            });
            if newly.loud.as_ref().is_none_or(|loud| !loud.is_empty()) {
                deinline_block(
                    &mut body.0,
                    &targets,
                    &decl_map,
                    &chunk_orphans_active,
                    &[],
                    &Enclosing::function(&[]),
                    None,
                    true,
                    true,
                    false,
                    &mut newly,
                );
            }
            scan_orphan_bodies(chunk_orphans, &targets, &decl_map, &chunk_orphans_active, &mut newly);
            crate::telemetry::count("converted_binders", newly.binders.len() as u64);
        }
        reordered |= newly.reordered;
        entering_assign_phase = false;
        match std::mem::take(&mut evidence_round) {
            EvidenceRound::Probe if newly.binders.is_empty() => {
                let admitted = admitted_pairs(&newly);
                if admitted.is_empty() {
                    let pending = match (&evidence_nested, &lines) {
                        (None, Some(lines)) => nested_pending(body, lines, &targets),
                        _ => FxHashSet::default(),
                    };
                    if !pending.is_empty() {
                        evidence_nested = Some(std::rc::Rc::new(pending));
                        evidence_round = EvidenceRound::Probe;
                        unchanged_targets = Some(targets);
                        previous = Some(newly);
                        continue;
                    }
                    break;
                }
                late_assign_phase(&mut assign_phase, &mut rounds, &aside);
                evidence_round = EvidenceRound::Admit(std::rc::Rc::new(admitted));
                unchanged_targets = Some(targets);
                previous = Some(newly);
                continue;
            }
            EvidenceRound::Admit(_) if newly.binders.is_empty() => break,
            _ => {}
        }
        if newly.binders.is_empty() {
            if !assign_phase && targets.iter().any(Target::waits_for_assign_phase) {
                assign_phase = true;
                entering_assign_phase = true;
                unchanged_targets = Some(targets);
                previous = Some(newly);
                continue;
            }
            if !constant_copies_done && let Some(lines) = &lines {
                constant_copies_done = true;
                if !lines.copies.constant_copies.is_empty() && late_assign_phase(&mut assign_phase, &mut rounds, &aside) {
                    newly.contested.clear();
                }
                let rebuilt = {
                    let _span = crate::telemetry::Span::new("D_CONSTANT_COPIES");
                    constant_copies::rebuild(body, &lines.copies, &write_counts)
                };
                if !rebuilt.binders.is_empty() {
                    current_captures = None;
                    converted.extend(rebuilt.binders.iter().cloned());
                    helper_cache.forget_rewritten(&rebuilt.bodies);
                    last_targets = Some(targets);
                    newly.binders = rebuilt.binders;
                    newly.bodies = rebuilt.bodies;
                    previous = Some(newly);
                    continue;
                }
            }
            if lines.is_some() && targets.iter().any(|target| target.evidence) && !evidence_search.exhausted() {
                evidence_round = EvidenceRound::Probe;
                unchanged_targets = Some(targets);
                previous = Some(newly);
                continue;
            }
            break;
        }
        current_captures = None;
        if newly.moved_functions {
            crate::functions::refresh(body);
        }
        converted.extend(newly.binders.iter().cloned());
        helper_cache.forget_rewritten(&newly.bodies);
        last_targets = Some(targets);
        previous = Some(newly);
        if search.exhausted() { break; }
    }
    if search.exhausted() {
        crate::reconstruction_stats::refuse_site("search_budget_exhausted");
    }
    let materialized = !orphans.is_empty() && materialize_orphans(body, chunk_orphans, &orphans, &converted);
    if materialized {
        crate::functions::refresh(body);
    }
    if !unfolded.is_empty() {
        refold_entry_stores(&mut body.0, &unfolded);
    }
    if !converted.is_empty() {
        {
            let _t = dprof::T::new(&dprof::COLLAPSE_US);
            let _span = crate::telemetry::Span::new("D_COLLAPSE_RESULTS");
            let captures = current_captures
                .unwrap_or_else(|| std::rc::Rc::new(census(body)));
            let holders = crate::functions::unshared(body).then(|| crate::functions::marked(body, |body| body.any_statement(&mut |statement|
                matches!(statement, Statement::Assign(assign) if value_call_decl(assign).is_some()))));
            let facts = Collapse { single_valued: &single_valued, captures: &captures, function: None, holders: holders.as_ref() };
            if holders.as_ref().is_none_or(|holders| !holders.is_empty()) {
                collapse_value_results(&mut body.0, &facts, &FxHashSet::default());
                crate::functions::refresh(body);
            }
        }
    }
    dprof::dump();
    Run { again: materialized, changed: normalized || folded || materialized || reordered || !unfolded.is_empty() || !converted.is_empty() }
}

fn is_match_trivia(s: &Statement) -> bool {
    matches!(s, Statement::Empty(_))
}

fn void_return_tails(stmts: &[Statement]) -> Vec<bool> {
    #[derive(Clone, Copy, PartialEq)]
    enum Suffix {
        Nothing,
        VoidReturn,
        Other,
    }
    let mut tails = vec![false; stmts.len()];
    let mut after = Suffix::Nothing;
    for (j, statement) in stmts.iter().enumerate().rev() {
        tails[j] = after == Suffix::VoidReturn;
        after = match (statement, after) {
            (statement, after) if is_match_trivia(statement) => after,
            (Statement::Return(ret), Suffix::Nothing) if ret.values.is_empty() => Suffix::VoidReturn,
            _ => Suffix::Other,
        };
    }
    tails
}

#[cfg(test)]
fn continues_with_void_return_only(rest: &[Statement]) -> bool {
    let mut seen = false;
    for s in rest {
        if is_match_trivia(s) {
            continue;
        }
        match s {
            Statement::Return(r) if r.values.is_empty() && !seen => seen = true,
            _ => return false,
        }
    }
    seen
}

fn tail_spine_len(stmts: &[Statement]) -> usize {
    let n = stmts.len();
    let last = stmts
        .iter()
        .rev()
        .find(|s| !is_match_trivia(s) && !matches!(s, Statement::Return(r) if r.values.is_empty()));
    match last {
        Some(Statement::If(f)) => {
            n + tail_spine_len(&f.then_block.lock().0) + tail_spine_len(&f.else_block.lock().0)
        }
        _ => n,
    }
}

fn nth_effective_index(stmts: &[Statement], from: usize, n: usize) -> Option<usize> {
    stmts
        .iter()
        .enumerate()
        .skip(from)
        .filter(|(_, s)| !is_match_trivia(s))
        .nth(n)
        .map(|(idx, _)| idx)
}

fn raw_width_for_effective(stmts: &[Statement], from: usize, max_eff: usize) -> usize {
    if max_eff == 0 {
        return 0;
    }
    let mut eff = 0usize;
    for (off, s) in stmts[from..].iter().enumerate() {
        if !is_match_trivia(s) {
            eff += 1;
            if eff == max_eff {
                return off + 1;
            }
        }
    }
    stmts.len() - from
}

struct Collapse<'a> {
    single_valued: &'a FxHashSet<RcLocal>,
    captures: &'a crate::deinline_safety::CaptureSafety,
    function: Option<usize>,
    holders: Option<&'a crate::functions::Marked>,
}

impl Collapse<'_> {
    fn stable_address(&self, address: &RValue) -> bool {
        match address {
            RValue::Literal(_) => true,
            RValue::Local(local) if self.captures.register_of(local, self.function) => true,
            _ => self.captures.unchanged_by_calls(address),
        }
    }
}

fn collapse_value_results(stmts: &mut Vec<Statement>, facts: &Collapse, live_out: &FxHashSet<RcLocal>) {
    let none = FxHashSet::default();
    for s in stmts.iter_mut() {
        match s {
            Statement::If(f) => {
                collapse_value_results(&mut f.then_block.lock().0, facts, &none);
                collapse_value_results(&mut f.else_block.lock().0, facts, &none);
            }
            Statement::While(w) => collapse_value_results(&mut w.block.lock().0, facts, &none),
            Statement::Repeat(r) => {
                let reads = condition_reads(&r.condition);
                collapse_value_results(&mut r.block.lock().0, facts, &reads);
            }
            Statement::NumericFor(nf) => collapse_value_results(&mut nf.block.lock().0, facts, &none),
            Statement::GenericFor(gf) => collapse_value_results(&mut gf.block.lock().0, facts, &none),
            _ => {}
        }
        visit_stmt_rvalues_mut(s, &mut |rv| {
            collapse_in_closures(rv, facts);
            true
        });
    }

    if !stmts.iter().any(|statement| matches!(statement, Statement::Assign(assign) if value_call_decl(assign).is_some())) {
        return;
    }
    let taken = std::mem::take(stmts);
    let n = taken.len();
    let mut last_read: FxHashMap<RcLocal, usize> = FxHashMap::default();
    let mut last_write: FxHashMap<RcLocal, usize> = FxHashMap::default();
    let mut rd: FxHashSet<RcLocal> = FxHashSet::default();
    let mut wr: FxHashSet<RcLocal> = FxHashSet::default();
    for (k, s) in taken.iter().enumerate() {
        collect_reads(std::slice::from_ref(s), &mut rd);
        for v in rd.drain() {
            last_read.insert(v, k);
        }
        collect_written(std::slice::from_ref(s), &mut wr);
        for v in wr.drain() {
            last_write.insert(v, k);
        }
    }
    let mut kept: Vec<(Statement, usize)> = Vec::with_capacity(n);
    let inert = |statement: &Statement| is_match_trivia(statement) || matches!(statement, Statement::Assign(a)
        if a.prefix && !a.parallel && a.left.len() == 1 && matches!(a.right.as_slice(), [RValue::Literal(_)]));
    for (i, statement) in taken.into_iter().enumerate().rev() {
        let at = kept.iter().rposition(|(kept, _)| !inert(kept));
        if let Some(at) = at
            && let Some((next, covers)) = kept.get(at)
            && let Statement::Assign(a) = &statement
            && let Some((v, call)) = value_call_decl(a)
            && count_local_reads(std::slice::from_ref(next), &v) == 1
            && last_read.get(&v).is_none_or(|k| k <= covers)
            && !live_out.contains(&v)
            && !crate::set_list::kept_apart(next)
            && last_write.get(&v).is_none_or(|&k| k < i + 1)
            && let Some(collapsed) = collapse_use(next, &v, call, facts)
        {
            kept[at] = (collapsed, *covers);
        } else {
            kept.push((statement, i));
        }
    }
    *stmts = kept.into_iter().rev().map(|(statement, _)| statement).collect();
}

fn value_call_decl(a: &Assign) -> Option<(RcLocal, &RValue)> {
    let rebuilt = |value: &RValue| matches!(value, RValue::Call(c) if c.rebuilt.is_some());
    if a.prefix && !a.parallel && a.left.len() == 1 && a.right.len() == 1 {
        if let LValue::Local(v) = &a.left[0]
            && (rebuilt(&a.right[0])
                || matches!(&a.right[0], RValue::Binary(binary)
                    if binary.operation == BinaryOperation::Or && rebuilt(&binary.right)))
        {
            return Some((v.clone(), &a.right[0]));
        }
    }
    None
}

fn collapse_use(s: &Statement, v: &RcLocal, call: &RValue, facts: &Collapse) -> Option<Statement> {
    let stable_address = |address: &RValue| facts.stable_address(address);
    let is_v = |rv: &RValue| matches!(rv, RValue::Local(x) if x == v);
    let is_not_v = |rv: &RValue| {
        matches!(rv, RValue::Unary(u)
            if u.operation == UnaryOperation::Not && is_v(&u.value))
    };
    let exactly_one = !is_multiple(call) || call_callee_local(call).is_some_and(|l| facts.single_valued.contains(l));
    let specific = match s {
        Statement::If(f) if is_v(&f.condition) || is_not_v(&f.condition) => {
            let cond = if is_v(&f.condition) {
                call.clone()
            } else {
                RValue::Unary(Unary {
                    node_origin: Default::default(),
                    value: Box::new(call.clone()),
                    operation: UnaryOperation::Not,
                })
            };
            Some(Statement::If(If {
                node_origin: Default::default(),
                condition: cond,
                then_block: f.then_block.clone(),
                else_block: f.else_block.clone(),
            }))
        }
        Statement::Return(r)
            if r.values.len() == 1 && is_v(&r.values[0]) && exactly_one =>
        {
            Some(Statement::Return(Return::new(vec![call.clone()])))
        }
        Statement::Assign(a)
            if a.right.len() == 1
                && is_v(&a.right[0])
                && !a.compound
                && a.left.iter().all(|left| lvalue_safe_for_collapse(left, &stable_address))
                && (a.left.len() == 1 || (exactly_one && a.left.iter().all(|left| !matches!(left, LValue::Index(_))))) =>
        {
            Some(Statement::Assign(Assign {
                node_origin: Default::default(),
                left: a.left.clone(),
                right: vec![call.clone()],
                prefix: a.prefix,
                parallel: a.parallel,
                compound: false,
            }))
        }
        _ => None,
    };
    specific.or_else(|| collapse_into_leading_value(s, v, call, exactly_one, facts))
}

fn collapse_into_leading_value(s: &Statement, v: &RcLocal, value: &RValue, exactly_one: bool, facts: &Collapse) -> Option<Statement> {
    if v.preserve_binding() {
        return None;
    }
    let register = |local: &RcLocal| facts.captures.register_of(local, facts.function);
    let unchanged = |read: &Earlier| {
        let Earlier::Value(read) = read;
        facts.captures.stable_at(read, facts.function) || facts.captures.unchanged_by_calls(read)
    };
    let mut host = s.clone();
    let mut placed = false;
    visit_leading_values(&mut host, &register, &mut |slot, evaluated_before, spread| {
        if !matches!(slot, RValue::Local(read) if read == v) {
            return false;
        }
        if (spread == Spread::One || exactly_one) && evaluated_before.iter().all(unchanged) {
            *slot = value.clone();
            placed = true;
        }
        true
    });
    placed.then(|| {
        crate::telemetry::count("collapse_into_leading_value", 1);
        select_prefix_calls(&mut host);
        host
    })
}

fn lvalue_safe_for_collapse(l: &LValue, stable_address: &dyn Fn(&RValue) -> bool) -> bool {
    match l {
        LValue::Local(_) | LValue::Global(_) => true,
        LValue::Index(index) => stable_address(&index.left) && stable_address(&index.right),
    }
}

fn call_callee_local(call: &RValue) -> Option<&RcLocal> {
    if let RValue::Call(c) = call {
        if let RValue::Local(l) = c.value.as_ref() {
            return Some(l);
        }
    }
    None
}

/// Does any `return <expr>` in `stmts` (recursing into nested control-flow blocks
/// but NOT into nested closures — their returns are not this function's) return a
/// single NON-scalar value (a call / method-call / vararg / select)? Such a helper
/// can yield MORE than one value when tail-called.
///
/// P7-A introduced Value targets with a call/method leaf (`return process(x)`),
/// reconstructed soundly as the single-LHS, truncated `local RESULT = helper(args)`.
/// But the cosmetic `collapse_value_results` pass would then spread that helper's
/// values into a MULTI-VALUE context — `return RESULT` -> `return helper(args)` (a
/// tail call propagates ALL values) or `a, b = RESULT` -> `a, b = helper(args)` —
/// where the original truncated to exactly one. Pre-P7-A every Value helper was
/// scalar (1-value), so the collapse was always sound; flagging call-return helpers
/// here lets `collapse_use` refuse exactly the multi-value-context arms for them.
/// Whether every call of a function with this body returns exactly one
/// value: each `return` lists one value that is not a call's or `...`'s
/// results, and no path runs off the end of the body.
pub(crate) fn returns_exactly_one(body: &[Statement]) -> bool {
    fn one_value_returns(stmts: &[Statement]) -> bool {
        stmts.iter().all(|statement| match statement {
            Statement::Return(ret) => {
                matches!(ret.values.as_slice(), [value]
                    if !matches!(value, RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_)))
            }
            Statement::If(f) => one_value_returns(&f.then_block.lock().0) && one_value_returns(&f.else_block.lock().0),
            Statement::While(w) => one_value_returns(&w.block.lock().0),
            Statement::Repeat(r) => one_value_returns(&r.block.lock().0),
            Statement::NumericFor(nf) => one_value_returns(&nf.block.lock().0),
            Statement::GenericFor(gf) => one_value_returns(&gf.block.lock().0),
            _ => true,
        })
    }
    fn always_returns(stmts: &[Statement]) -> bool {
        match stmts.iter().rev().find(|statement| !is_match_trivia(statement)) {
            Some(Statement::Return(_)) => true,
            Some(Statement::If(f)) => always_returns(&f.then_block.lock().0) && always_returns(&f.else_block.lock().0),
            Some(Statement::While(w)) => matches!(w.condition, RValue::Literal(Literal::Boolean(true)))
                && !has_owned_break(&w.block.lock().0),
            Some(Statement::Repeat(r)) => matches!(r.condition, RValue::Literal(Literal::Boolean(false)))
                && !has_owned_break(&r.block.lock().0),
            _ => false,
        }
    }
    one_value_returns(body) && always_returns(body)
}

pub(crate) fn count_local_reads(stmts: &[Statement], v: &RcLocal) -> usize {
    local_queries::count_reads(stmts, v, usize::MAX)
}

/// [`count_local_reads`] `== 1`, stopping at a second one.
pub(crate) fn reads_once(stmts: &[Statement], v: &RcLocal) -> bool {
    local_queries::count_reads(stmts, v, 2) == 1
}

/// Insert every local READ within `stmts` (recursively into nested blocks and
/// closure bodies). Mirrors `count_local_reads`/`rvalue_closure_reads` exactly
/// (set-presence ⟺ count > 0), but enumerates all read locals instead of
/// counting one.
pub(crate) fn collect_reads(stmts: &[Statement], out: &mut FxHashSet<RcLocal>) {
    for s in stmts {
        s.visit_local_reads(&mut |r| {
            out.insert(r.clone());
            true
        });
        match s {
            Statement::If(f) => {
                collect_reads(&f.then_block.lock().0, out);
                collect_reads(&f.else_block.lock().0, out);
            }
            Statement::While(w) => collect_reads(&w.block.lock().0, out),
            Statement::Repeat(r) => collect_reads(&r.block.lock().0, out),
            Statement::NumericFor(nf) => collect_reads(&nf.block.lock().0, out),
            Statement::GenericFor(gf) => collect_reads(&gf.block.lock().0, out),
            _ => {}
        }
        visit_stmt_rvalues(s, &mut |rv| {
            collect_reads_in_closures(rv, out);
            true
        });
    }
}

fn collect_reads_in_closures(rv: &RValue, out: &mut FxHashSet<RcLocal>) {
    match rv {
        RValue::Closure(c) => collect_reads(&c.function.0.lock().body.0, out),
        RValue::Call(c) => {
            collect_reads_in_closures(&c.value, out);
            for a in &c.arguments {
                collect_reads_in_closures(a, out);
            }
        }
        RValue::MethodCall(m) => {
            collect_reads_in_closures(&m.value, out);
            for a in &m.arguments {
                collect_reads_in_closures(a, out);
            }
        }
        RValue::Index(ix) => {
            collect_reads_in_closures(&ix.left, out);
            collect_reads_in_closures(&ix.right, out);
        }
        RValue::Unary(u) => collect_reads_in_closures(&u.value, out),
        RValue::Binary(b) => {
            collect_reads_in_closures(&b.left, out);
            collect_reads_in_closures(&b.right, out);
        }
        RValue::Table(t) => {
            for (k, val) in &t.0 {
                if let Some(k) = k {
                    collect_reads_in_closures(k, out);
                }
                collect_reads_in_closures(val, out);
            }
        }
        RValue::Select(Select::Call(c)) => {
            collect_reads_in_closures(&c.value, out);
            for a in &c.arguments {
                collect_reads_in_closures(a, out);
            }
        }
        RValue::Select(Select::MethodCall(m)) => {
            collect_reads_in_closures(&m.value, out);
            for a in &m.arguments {
                collect_reads_in_closures(a, out);
            }
        }
        RValue::IfExpression(e) => {
            collect_reads_in_closures(&e.condition, out);
            collect_reads_in_closures(&e.then_value, out);
            collect_reads_in_closures(&e.else_value, out);
        }
        _ => {}
    }
}

fn condition_reads(condition: &RValue) -> FxHashSet<RcLocal> {
    let mut reads = FxHashSet::default();
    collect_reads(&[Statement::Return(Return::new(vec![condition.clone()]))], &mut reads);
    reads
}

#[derive(Clone, Copy, Default)]
struct Enclosing<'a> {
    before: &'a [Statement],
    after: &'a [Statement],
    vars: &'a [RcLocal],
    looping: bool,
    until: Option<&'a RValue>,
    parent: Option<&'a Enclosing<'a>>,
    params: &'a [RcLocal],
    guard: Option<&'a RValue>,
}

impl<'a> Enclosing<'a> {
    fn function(params: &'a [RcLocal]) -> Self {
        Self { params, ..Self::default() }
    }

    fn nested(parent: &'a Enclosing<'a>, before: &'a [Statement], after: &'a [Statement]) -> Self {
        Self { before, after, parent: Some(parent), ..Self::default() }
    }

    fn declared_outside(&self) -> FxHashMap<RcLocal, usize> {
        let mut declared = FxHashMap::default();
        let mut node = self;
        let mut depth = 0;
        loop {
            for var in node.vars {
                declared.entry(var.clone()).or_insert(depth);
            }
            for statement in node.before {
                if let Statement::Assign(assign) = statement
                    && assign.prefix
                {
                    for left in &assign.left {
                        if let LValue::Local(local) = left {
                            declared.entry(local.clone()).or_insert(depth + 1);
                        }
                    }
                }
            }
            let Some(parent) = node.parent else {
                for param in node.params {
                    declared.entry(param.clone()).or_insert(depth);
                }
                return declared;
            };
            node = parent;
            depth += 1;
        }
    }

    fn read_after(&self, local: &RcLocal, depth: usize) -> bool {
        let mut node = self;
        for _ in 0..depth {
            if node.looping || block_reads_local(node.after, local) {
                return true;
            }
            let Some(parent) = node.parent else { return false };
            node = parent;
        }
        node.until.is_some_and(|until| reads_local(until, local))
    }
}

#[derive(Default)]
struct Liveness<'a> {
    index: Option<FxHashMap<RcLocal, usize>>,
    around: Option<&'a Enclosing<'a>>,
    declared_outside: std::cell::OnceCell<FxHashMap<RcLocal, usize>>,
}

impl<'a> Liveness<'a> {
    fn new(around: &'a Enclosing<'a>) -> Self {
        Self { around: Some(around), ..Self::default() }
    }

    fn spliced(&mut self, stmts: &[Statement], start: usize, removed: usize, added: usize) {
        let Some(index) = &mut self.index else { return };
        let after = stmts.len() - start - added;
        index.retain(|_, from_end| *from_end <= after || *from_end > after + removed);
        record_last_occ(stmts, start..start + added, index);
    }

    fn live_after_block(&self, local: &RcLocal) -> bool {
        let Some(around) = self.around else { return false };
        let depth = self.declared_outside.get_or_init(|| around.declared_outside()).get(local).copied().unwrap_or(0);
        around.read_after(local, depth)
    }
}

fn build_last_occ(stmts: &[Statement], from: usize) -> FxHashMap<RcLocal, usize> {
    let mut last_occ: FxHashMap<RcLocal, usize> = FxHashMap::default();
    record_last_occ(stmts, from..stmts.len(), &mut last_occ);
    last_occ
}

fn record_last_occ(stmts: &[Statement], range: std::ops::Range<usize>, last_occ: &mut FxHashMap<RcLocal, usize>) {
    let mut occ: FxHashSet<RcLocal> = FxHashSet::default();
    for k in range {
        collect_reads(&stmts[k..=k], &mut occ);
        collect_written(&stmts[k..=k], &mut occ);
        let from_end = stmts.len() - k;
        for v in occ.drain() {
            last_occ.entry(v).and_modify(|last| *last = from_end.min(*last)).or_insert(from_end);
        }
    }
}

fn tail_has_live(
    last_occ: &mut Liveness,
    stmts: &[Statement],
    from: usize,
    tail_start: usize,
    set: &FxHashSet<RcLocal>,
) -> bool {
    if set.is_empty() {
        return false;
    }
    let idx = last_occ.index.get_or_insert_with(|| build_last_occ(stmts, from));
    let tail = stmts.len() - tail_start;
    set.iter().any(|v| idx.get(v).is_some_and(|&from_end| from_end <= tail)) || set.iter().any(|v| last_occ.live_after_block(v))
}

fn collapse_in_closures(rv: &mut RValue, facts: &Collapse) {
    if let RValue::Closure(c) = rv {
        if facts.holders.is_some_and(|holders| !holders.holds(&c.function)) {
            return;
        }
        let inner = Collapse { function: Some(Arc::as_ptr(&c.function.0) as usize), ..*facts };
        collapse_value_results(&mut c.function.0.lock().body.0, &inner, &FxHashSet::default());
        return;
    }
    rv.visit_rvalues_mut(&mut |child| {
        collapse_in_closures(child, facts);
        true
    });
}

fn negate_canon(cond: RValue) -> RValue {
    match cond {
        RValue::Unary(u) if u.operation == UnaryOperation::Not => *u.value,
        RValue::Binary(b)
            if matches!(
                b.operation,
                BinaryOperation::Equal | BinaryOperation::NotEqual
            ) =>
        {
            let operation = if b.operation == BinaryOperation::Equal {
                BinaryOperation::NotEqual
            } else {
                BinaryOperation::Equal
            };
            RValue::Binary(Binary {
                node_origin: Default::default(),
                left: b.left,
                right: b.right,
                operation,
            })
        }
        other => RValue::Unary(Unary {
            node_origin: Default::default(),
            value: Box::new(other),
            operation: UnaryOperation::Not,
        }),
    }
}

fn cond_exact_invertible(_c: &RValue) -> bool {
    true
}

pub(crate) fn canon(stmts: &[Statement]) -> Vec<Statement> {
    canon_tail(stmts, true)
}

#[derive(Clone, Default)]
struct Window {
    statements: std::rc::Rc<Vec<Statement>>,
    range: std::ops::Range<usize>,
}

impl Window {
    fn owned(statements: Vec<Statement>) -> Self {
        let range = 0..statements.len();
        Self { statements: std::rc::Rc::new(statements), range }
    }
}

impl std::ops::Deref for Window {
    type Target = [Statement];

    fn deref(&self) -> &[Statement] {
        &self.statements[self.range.clone()]
    }
}

#[derive(Default)]
struct CanonCache {
    windows: FxHashMap<(usize, usize), Window>,
    middle: Option<std::rc::Rc<Vec<Statement>>>,
    last: Vec<Option<Window>>,
    nodes: Vec<usize>,
    returned: Option<Window>,
    returned_shape: Option<Option<usize>>,
    returned_nodes: Option<usize>,
    returned_prefix: Option<Option<std::rc::Rc<(Vec<Statement>, Vec<RValue>)>>>,
    returns: Option<bool>,
    kinds: Option<u32>,
}

impl CanonCache {
    fn clear(&mut self) {
        self.windows.clear();
        self.returned = None;
        self.returned_shape = None;
        self.returned_nodes = None;
        self.returned_prefix = None;
        self.kinds = None;
    }

    fn returns(&mut self, stmts: &[Statement]) -> bool {
        *self.returns.get_or_insert_with(|| block_always_returns(stmts))
    }

    fn kinds(&mut self, statement: &Statement) -> u32 {
        *self.kinds.get_or_insert_with(|| {
            fn walk(value: &RValue, kinds: &mut u32) {
                *kinds |= kind_bit(value);
                value.visit_rvalues(&mut |child| {
                    walk(child, kinds);
                    true
                });
            }
            let mut kinds = 0;
            visit_stmt_rvalues(statement, &mut |value| {
                walk(value, &mut kinds);
                true
            });
            kinds
        })
    }

    fn spliced(&mut self, stmts: &[Statement], start: usize, removed: usize, added: usize) {
        self.clear();
        match self.middle.as_mut().map(std::rc::Rc::get_mut) {
            Some(Some(middle)) => {
                middle.splice(
                    start..start + removed,
                    stmts[start..start + added].iter().map(|statement| canon_statement(statement.clone(), false)),
                );
            }
            _ => self.middle = None,
        }
        if !self.last.is_empty() {
            self.last.splice(start..start + removed, std::iter::repeat_n(None, added));
        }
        self.nodes.truncate(start + 1);
        self.returns = None;
        self.kinds = None;
    }

    fn middle(&mut self, stmts: &[Statement]) -> &std::rc::Rc<Vec<Statement>> {
        self.middle.get_or_insert_with(|| {
            std::rc::Rc::new(stmts.iter().map(|statement| canon_statement(statement.clone(), false)).collect())
        })
    }

    fn last(&mut self, stmts: &[Statement], at: usize) -> Window {
        if self.last.is_empty() {
            self.last.resize(stmts.len(), None);
        }
        self.last[at].get_or_insert_with(|| {
            Window::owned(vec![canon_statement(stmts[at].clone(), true)])
        }).clone()
    }

    fn returned(&mut self, stmts: &[Statement], start: usize) -> Window {
        if let Some(window) = &self.returned {
            return window.clone();
        }
        let window = Window::owned(canon_recurse(canon_top(&stmts[start..], true), true));
        self.returned = Some(window.clone());
        window
    }

    fn returned_shape(&mut self, window: &[Statement]) -> Option<usize> {
        *self.returned_shape.get_or_insert_with(|| {
            (!block_has_void_return(window) && !has_depth_zero_loop_control(window, 0))
                .then(|| canon_top_len(window, true))
        })
    }

    fn returned_nodes(&mut self, window: &[Statement]) -> usize {
        *self.returned_nodes.get_or_insert_with(|| window.iter().map(dbg_stmt_node_count).sum())
    }

    fn returned_prefix(&mut self, stmts: &[Statement], start: usize) -> Option<std::rc::Rc<(Vec<Statement>, Vec<RValue>)>> {
        self.returned_prefix.get_or_insert_with(|| returned_before(&stmts[start..]).map(std::rc::Rc::new)).clone()
    }

    fn nodes(&mut self, stmts: &[Statement], start: usize, w: usize) -> usize {
        if self.nodes.is_empty() {
            self.nodes.push(0);
        }
        while self.nodes.len() <= start + w {
            let total = self.nodes[self.nodes.len() - 1] + dbg_stmt_node_count(&stmts[self.nodes.len() - 1]);
            self.nodes.push(total);
        }
        self.nodes[start + w] - self.nodes[start]
    }

    fn canonical(&mut self, stmts: &[Statement], start: usize, w: usize) -> Window {
        let mut real: Vec<usize> = (start..start + w).filter(|&k| !is_match_trivia(&stmts[k])).collect();
        if real.last().is_some_and(|&k| matches!(&stmts[k], Statement::Return(r) if r.values.is_empty())) {
            real.pop();
        }
        let (Some(&first), Some((&tail, body))) = (real.first(), real.split_last()) else { return Window::default() };
        let distributed = body.last().is_some_and(|&k| {
            matches!(&stmts[k], Statement::If(f) if distributes_return(f, std::slice::from_ref(&stmts[tail])))
        });
        if distributed || body.iter().any(|&k| is_foldable_guard(&stmts[k])) {
            return Window::owned(canon_recurse(canon_top(&stmts[start..start + w], true), true));
        }
        if body.is_empty() {
            return self.last(stmts, tail);
        }
        let middle = self.middle(stmts).clone();
        let contiguous = tail + 1 - first == real.len();
        if contiguous && !matches!(stmts[tail], Statement::If(_)) {
            return Window { statements: middle, range: first..tail + 1 };
        }
        let mut out = Vec::with_capacity(real.len());
        out.extend(body.iter().map(|&k| middle[k].clone()));
        out.push(self.last(stmts, tail)[0].clone());
        Window::owned(out)
    }
}

fn canon_statement(statement: Statement, tail: bool) -> Statement {
    let mut statement = [canon_children_owned(statement, tail)];
    fuse_assign_diamond(&mut statement[0]);
    if tail {
        fuse_return_diamond(&mut statement);
    }
    let [statement] = statement;
    statement
}

fn canon_window(
    cache: &mut CanonCache,
    t: &Target,
    stmts: &[Statement],
    start: usize,
    w: usize,
) -> Window {
    if let Some(c) = cache.windows.get(&(start, w)) {
        return c.clone();
    }
    dprof::inc(&dprof::CANON_RECURSE_CALLS, 1);
    crate::telemetry::count("canonicalize_calls", 1);
    let _t = dprof::T::new(&dprof::CANON_RECURSE_US);
    let nodes = cache.nodes(stmts, start, w);
    if t.search.exhausted() || !t.search.spend(nodes) {
        return Window::default();
    }
    let c = cache.canonical(stmts, start, w);
    #[cfg(debug_assertions)]
    {
        let whole = canon_recurse(canon_top(&stmts[start..start + w], true), true);
        debug_assert_eq!(format!("{:?}", &*c), format!("{whole:?}"), "the window from canonical statements is its canon");
    }
    cache.windows.insert((start, w), c.clone());
    c
}

fn canon_tail(stmts: &[Statement], tail: bool) -> Vec<Statement> {
    let canonical = canon_recurse(canon_top(stmts, tail), tail);
    if tail { canonical } else { nest_value_return_guards(canonical) }
}

fn nest_value_return_guards(stmts: Vec<Statement>) -> Vec<Statement> {
    fn returns(stmts: &[Statement], void: &mut bool, value: &mut bool) {
        for statement in stmts {
            match statement {
                Statement::Return(ret) if ret.values.is_empty() => *void = true,
                Statement::Return(_) => *value = true,
                Statement::If(branch) => {
                    returns(&branch.then_block.lock().0, void, value);
                    returns(&branch.else_block.lock().0, void, value);
                }
                _ => {}
            }
        }
    }
    let at = stmts.iter().position(|statement| {
        let Statement::If(branch) = statement else { return false };
        let (mut void, mut value) = (false, false);
        returns(std::slice::from_ref(statement), &mut void, &mut value);
        value && !void && is_open_guard(branch)
    });
    let Some(at) = at else { return stmts };
    if stmts[at + 1..].iter().all(is_match_trivia) {
        return stmts;
    }
    let mut stmts = stmts;
    let rest = nest_value_return_guards(stmts.split_off(at + 1));
    let guard = stmts.pop().expect("the guard");
    stmts.extend(graft(vec![guard], rest));
    stmts
}

fn canon_top(stmts: &[Statement], tail: bool) -> Vec<Statement> {
    let mut s: Vec<Statement> = stmts.iter().filter(|st| !is_match_trivia(st)).cloned().collect();
    if tail {
        if matches!(s.last(), Some(Statement::Return(r)) if r.values.is_empty()) {
            s.pop();
        }
        s = unguard(s);
    }
    s
}

fn scan_orphan_bodies(
    orphans: &[(RcLocal, Closure)],
    targets: &[Target],
    decl_map: &FxHashMap<RcLocal, std::ops::Range<usize>>,
    active: &[usize],
    newly: &mut Progress,
) {
    let loud = newly.loud.take();
    for (_, closure) in orphans {
        let fp = Arc::as_ptr(&closure.function.0);
        let active = function_scope(active, targets, fp, newly);
        let mut function = closure.function.0.lock();
        let function = &mut *function;
        if let Some(lines) = &newly.lines {
            lines.protos.borrow_mut().insert(fp, function.bytecode_proto_id);
        }
        deinline_block(
            &mut function.body.0,
            targets,
            decl_map,
            &active,
            &[],
            &Enclosing::function(&function.parameters),
            Some(fp),
            true,
            true,
            false,
            newly,
        );
    }
    newly.loud = loud;
}

fn function_scope<'a>(active: &'a [usize], targets: &[Target], fp: FnPtr, newly: &Progress) -> std::borrow::Cow<'a, [usize]> {
    let Some(own) = newly.orphan_scopes.get(&Some(fp)) else { return std::borrow::Cow::Borrowed(active) };
    let twin = |index: usize| newly.orphan_twins.get(&targets[index].f_local);
    let shadowed = |index: usize| twin(index).is_some_and(|class| own.iter().any(|&mine| twin(mine) == Some(class)));
    std::borrow::Cow::Owned(active.iter().copied().filter(|&index| !shadowed(index)).chain(own.iter().copied()).collect())
}

fn inert_declaration(statement: &Statement) -> bool {
    fn inert(value: &RValue) -> bool {
        match value {
            RValue::Literal(_) => true,
            RValue::Table(table) => table.0.iter().all(|(key, item)| key.as_ref().is_none_or(|key| matches!(key, RValue::Literal(_))) && inert(item)),
            _ => false,
        }
    }
    matches!(statement, Statement::Assign(declaration)
        if declaration.prefix
            && !declaration.parallel
            && matches!(declaration.left.as_slice(), [LValue::Local(_)])
            && match declaration.right.as_slice() {
                [] => true,
                [RValue::Table(table)] => !table.0.is_empty() && inert(&declaration.right[0]),
                [value] => inert(value),
                _ => false,
            })
}

fn tests_like(t: &Target, pattern: &[Statement], guard: &RValue, param: &RcLocal) -> bool {
    pattern.iter().any(|statement| {
        let tests = |condition: &RValue| {
            let mut b = Bindings::default();
            unify_rvalue(&t.ctx(), condition, guard, &mut b).is_ok() && matches!(b.params.get(param), Some(RValue::Local(_)))
        };
        matches!(statement, Statement::If(branch) if tests(&branch.condition))
            || nested_blocks(statement).iter().any(|block| tests_like(t, &block.lock().0, guard, param))
    })
}

fn interleaved_declaration(stmts: &[Statement], i: usize) -> Option<usize> {
    stmts.get(i)?;
    (i + 1..=(i + 2).min(stmts.len().saturating_sub(2))).find(|&at| inert_declaration(&stmts[at]))
}

const LITERAL_RESULT_DISTANCE: usize = 16;

fn distant_literal_results(stmts: &[Statement], i: usize, ordered: &[usize], targets: &[Target]) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    for &index in ordered {
        let t = &targets[index];
        let Some(Statement::Assign(last)) = t.pat.last() else { continue };
        let ([LValue::Local(result)], [RValue::Literal(literal)]) = (last.left.as_slice(), last.right.as_slice()) else { continue };
        if !last.prefix || !t.returns.contains(result) {
            continue;
        }
        let mut end = i;
        let mut left = t.pat.len() - 1;
        while left > 0 && end < stmts.len() {
            if !is_match_trivia(&stmts[end]) {
                left -= 1;
            }
            end += 1;
        }
        if left > 0 || end >= stmts.len() {
            continue;
        }
        let declares = |statement: &Statement| {
            matches!(statement, Statement::Assign(declaration)
                if declaration.prefix
                    && !declaration.parallel
                    && matches!(declaration.left.as_slice(), [LValue::Local(_)])
                    && matches!(declaration.right.as_slice(), [RValue::Literal(value)] if value == literal))
        };
        if declares(&stmts[end]) {
            continue;
        }
        let Some(at) = (end + 1..stmts.len().min(end + 1 + LITERAL_RESULT_DISTANCE)).find(|&at| declares(&stmts[at])) else { continue };
        let Statement::Assign(declaration) = &stmts[at] else { unreachable!() };
        let LValue::Local(local) = &declaration.left[0] else { unreachable!() };
        if count_local_reads(&stmts[end..at], local) == 0 && !found.contains(&(end, at)) {
            found.push((end, at));
        }
    }
    found
}

fn arg_nested_reads(value: &RValue, local: &RcLocal) -> usize {
    let mut count = 0;
    value.visit_rvalues(&mut |child| {
        count += usize::from(matches!(child, RValue::Local(read) if read == local)) + arg_nested_reads(child, local);
        true
    });
    count
}

fn is_initialized_declaration(statement: &Statement) -> bool {
    matches!(statement, Statement::Assign(declaration)
        if declaration.prefix && !declaration.parallel && declaration.left.len() == 1 && declaration.right.len() == 1)
}

fn joined_guard_splits(statement: &Statement) -> Vec<(RValue, Statement)> {
    fn conjuncts(condition: &RValue, out: &mut Vec<RValue>) {
        match condition {
            RValue::Binary(Binary { operation: BinaryOperation::And, left, right, .. }) => {
                conjuncts(left, out);
                conjuncts(right, out);
            }
            other => out.push(other.clone()),
        }
    }
    let joined = |parts: &[RValue]| {
        parts.iter().cloned().reduce(|left, right| Binary::new(left, right, BinaryOperation::And).into()).expect("a condition")
    };
    let Statement::If(node) = statement else { return Vec::new() };
    if !matches!(node.condition, RValue::Binary(Binary { operation: BinaryOperation::And, .. })) || !node.else_block.lock().0.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    conjuncts(&node.condition, &mut parts);
    let block = node.then_block.lock().0.clone();
    let nested = |parts: &[RValue]| {
        parts.iter().rev().fold(block.clone(), |inner, part| vec![If::new(part.clone(), Block(inner), Block::default()).into()])
    };
    let mut splits = Vec::new();
    for k in 1..parts.len() {
        let outer = joined(&parts[..k]);
        splits.push((outer.clone(), If::new(joined(&parts[k..]), Block(block.clone()), Block::default()).into()));
        if parts.len() - k > 1 {
            splits.push((outer, nested(&parts[k..]).remove(0)));
        }
    }
    splits
}

fn fuse_assign_diamond(statement: &mut Statement) {
    fn single_store(block: &Block) -> Option<(RcLocal, RValue)> {
        let mut real = block.0.iter().filter(|s| !matches!(s, Statement::Empty(_)));
        match (real.next(), real.next()) {
            (Some(Statement::Assign(a)), None)
                if !a.prefix && !a.parallel && !a.compound && a.left.len() == 1 && a.right.len() == 1 =>
            {
                let LValue::Local(local) = &a.left[0] else { return None };
                Some((local.clone(), a.right[0].clone()))
            }
            _ => None,
        }
    }
    let Statement::If(f) = &*statement else {
        return;
    };
    let (Some((then_local, then_value)), Some((else_local, else_value))) =
        (single_store(&f.then_block.lock()), single_store(&f.else_block.lock()))
    else {
        return;
    };
    if then_local != else_local {
        return;
    }
    let mut condition = f.condition.clone();
    if let Some(value) = crate::select_value(&mut condition, then_value, else_value) {
        *statement = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(then_local)],
            right: vec![value],
            prefix: false,
            parallel: false,
            compound: false,
        });
    }
}

fn fold_select_temp(stmts: &mut Vec<Statement>) {
    let real: Vec<usize> = (0..stmts.len()).filter(|&i| !is_match_trivia(&stmts[i])).collect();
    let [.., decl_at, ret_at] = real[..] else { return };
    let (Statement::Assign(decl), Statement::Return(ret)) = (&stmts[decl_at], &stmts[ret_at]) else {
        return;
    };
    let ([LValue::Local(temp)], [init], [RValue::Binary(select)]) =
        (decl.left.as_slice(), decl.right.as_slice(), ret.values.as_slice())
    else {
        return;
    };
    if !decl.prefix
        || decl.parallel
        || !matches!(select.operation, BinaryOperation::Or | BinaryOperation::And)
        || !matches!(select.left.as_ref(), RValue::Local(read) if read == temp)
        || select.right.any_local_read(&mut |read| read == temp)
        || init.any_local_read(&mut |read| read == temp)
        || !is_scalar_return_value(init)
    {
        return;
    }
    let folded = Binary::new(init.clone(), select.right.as_ref().clone(), select.operation).into();
    stmts[ret_at] = Statement::Return(Return::new(vec![folded]));
    stmts.remove(decl_at);
}

fn fuse_return_diamond(stmts: &mut [Statement]) {
    fn single_value(block: &Block) -> Option<RValue> {
        let mut real = block.0.iter().filter(|s| !matches!(s, Statement::Empty(_)));
        match (real.next(), real.next()) {
            (Some(Statement::Return(r)), None)
                if r.values.len() == 1
                    && (is_scalar_return_value(&r.values[0]) || matches!(r.values[0], RValue::Select(_))) =>
            {
                Some(r.values[0].clone())
            }
            _ => None,
        }
    }
    let Some(Statement::If(f)) = stmts.last() else {
        return;
    };
    let (Some(then_value), Some(else_value)) =
        (single_value(&f.then_block.lock()), single_value(&f.else_block.lock()))
    else {
        return;
    };
    let mut condition = f.condition.clone();
    if let Some(value) = crate::select_value(&mut condition, then_value, else_value) {
        *stmts.last_mut().unwrap() = Statement::Return(Return::new(vec![value]));
    }
}

fn canon_recurse(s: Vec<Statement>, tail: bool) -> Vec<Statement> {
    let n = s.len();
    let mut s: Vec<Statement> = s
        .into_iter()
        .enumerate()
        .map(|(j, st)| canon_children_owned(st, tail && j + 1 == n))
        .collect();
    for statement in &mut s {
        fuse_assign_diamond(statement);
    }
    if tail {
        fuse_return_diamond(&mut s);
    }
    s
}

fn canon_children_owned(s: Statement, tail: bool) -> Statement {
    let arm = |block: &Block| {
        let mut stmts = canon_tail(&block.0, tail);
        if tail {
            fold_select_temp(&mut stmts);
        }
        stmts
    };
    match s {
        Statement::If(f) => Statement::If(If::new(
            f.condition,
            Block(arm(&f.then_block.lock())),
            Block(arm(&f.else_block.lock())),
        )),
        Statement::While(w) => Statement::While(While::new(
            w.condition,
            Block(canon_tail(&w.block.lock().0, false)),
        )),
        Statement::Repeat(r) => Statement::Repeat(Repeat::new(
            r.condition,
            Block(canon_tail(&r.block.lock().0, false)),
        )),
        Statement::NumericFor(nf) => Statement::NumericFor(Box::new(NumericFor {
            block: Arc::new(Mutex::new(Block(canon_tail(&nf.block.lock().0, false)))),
            initial: nf.initial,
            limit: nf.limit,
            step: nf.step,
            counter: nf.counter,
        })),
        Statement::GenericFor(gf) => Statement::GenericFor(GenericFor {
            res_locals: gf.res_locals,
            right: gf.right,
            block: Arc::new(Mutex::new(Block(canon_tail(&gf.block.lock().0, false)))),
            origin: gf.origin,
        }),
        other => other,
    }
}

fn unguard(stmts: Vec<Statement>) -> Vec<Statement> {
    unguard_owned(stmts.into_iter())
}

fn unguard_owned(mut stmts: std::vec::IntoIter<Statement>) -> Vec<Statement> {
    let mut out: Vec<Statement> = Vec::new();
    while let Some(statement) = stmts.next() {
        if let Statement::If(f) = &statement {
            let guard: Option<(Vec<Statement>, Option<RValue>)> = {
                let then = f.then_block.lock();
                let els = f.else_block.lock();
                if els.0.is_empty() {
                    match then.0.split_last() {
                        Some((Statement::Return(r), prefix)) if r.values.is_empty() => {
                            Some((prefix.to_vec(), None))
                        }
                        Some((Statement::Return(r), prefix)) if r.values.len() == 1 => {
                            Some((prefix.to_vec(), Some(r.values[0].clone())))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            };
            let open = guard.is_none() && is_open_guard(f);
            let distributes = guard.is_none() && !open && distributes_return(f, stmts.as_slice());
            if let Some((mut early_prefix, ret_val)) = guard {
                if !stmts.as_slice().is_empty() {
                    let Statement::If(f) = statement else { unreachable!() };
                    let cond = f.condition;
                    let folded = unguard_owned(stmts);
                    if let Some(x) = ret_val {
                        early_prefix.push(Statement::Return(Return::new(vec![x])));
                    }
                    out.push(Statement::If(If::new(
                        negate_canon(cond),
                        Block(folded),
                        Block(early_prefix),
                    )));
                    return out;
                }
            } else if open && !stmts.as_slice().is_empty() {
                let folded = unguard_owned(stmts);
                out.extend(graft(vec![statement], folded));
                return out;
            } else if distributes {
                let rest: Vec<Statement> = stmts.filter(|s| !is_match_trivia(s)).collect();
                out.extend(graft_all(vec![statement], &rest));
                return out;
            }
        }
        out.push(statement);
    }
    out
}

fn open_ends(stmts: &[Statement]) -> Option<usize> {
    match stmts.iter().rev().find(|s| !is_match_trivia(s)) {
        None => Some(1),
        Some(Statement::Return(r)) => (r.values.len() <= 1).then_some(0),
        Some(Statement::If(f)) => {
            let then = open_ends(&f.then_block.lock().0)?;
            let els = open_ends(&f.else_block.lock().0)?;
            Some(then + els)
        }
        Some(Statement::Break(_) | Statement::Continue(_) | Statement::Goto(_) | Statement::Label(_)) => None,
        Some(_) => Some(1),
    }
}

fn is_open_guard(f: &If) -> bool {
    let then = open_ends(&f.then_block.lock().0);
    let els = open_ends(&f.else_block.lock().0);
    matches!((then, els), (Some(a), Some(b)) if a + b == 1)
}

fn graft(mut stmts: Vec<Statement>, rest: Vec<Statement>) -> Vec<Statement> {
    if let Some(at) = stmts.iter().rposition(|s| !is_match_trivia(s))
        && let Statement::If(f) = &stmts[at]
    {
        let then = f.then_block.lock().0.clone();
        let els = f.else_block.lock().0.clone();
        let (then, els) = if open_ends(&then) == Some(1) {
            (graft(then, rest), els)
        } else {
            (then, graft(els, rest))
        };
        stmts[at] = If::new(f.condition.clone(), Block(then), Block(els)).into();
        return stmts;
    }
    stmts.extend(rest);
    stmts
}

fn distributes_return(f: &If, rest: &[Statement]) -> bool {
    let mut real = rest.iter().filter(|s| !is_match_trivia(s));
    let (Some(Statement::Return(ret)), None) = (real.next(), real.next()) else { return false };
    ret.values.len() == 1 && is_distributing_if(f)
}

fn is_distributing_if(f: &If) -> bool {
    let then = f.then_block.lock();
    let els = f.else_block.lock();
    matches!((open_ends(&then.0), open_ends(&els.0)), (Some(a), Some(b)) if a + b >= 2)
        && (block_has_return(&then.0) || block_has_return(&els.0))
}

fn graft_all(mut stmts: Vec<Statement>, rest: &[Statement]) -> Vec<Statement> {
    if open_ends(&stmts) == Some(0) {
        return stmts;
    }
    if let Some(at) = stmts.iter().rposition(|s| !is_match_trivia(s))
        && let Statement::If(f) = &stmts[at]
    {
        let then = graft_all(f.then_block.lock().0.clone(), rest);
        let els = graft_all(f.else_block.lock().0.clone(), rest);
        stmts[at] = If::new(f.condition.clone(), Block(then), Block(els)).into();
        return stmts;
    }
    stmts.extend(rest.iter().cloned());
    stmts
}

fn is_foldable_guard(s: &Statement) -> bool {
    if let Statement::If(f) = s {
        let guard = {
            let then = f.then_block.lock();
            let els = f.else_block.lock();
            els.0.is_empty()
                && matches!(then.0.last(), Some(Statement::Return(r)) if r.values.len() <= 1)
        };
        guard || is_open_guard(f)
    } else {
        false
    }
}

fn canon_top_len(stmts: &[Statement], tail: bool) -> usize {
    let n = canon_top_len_of(stmts.iter(), tail);
    debug_assert_eq!(
        n,
        canon_top(stmts, tail).len(),
        "canon_top_len must mirror canon_top length exactly"
    );
    n
}

fn canon_top_len_of<'a, I>(stmts: I, tail: bool) -> usize
where
    I: DoubleEndedIterator<Item = &'a Statement> + Clone,
{
    dprof::inc(&dprof::CANON_TOP_LEN_CALLS, 1);
    crate::telemetry::count("canonical_top_length_calls", 1);
    let _t = dprof::T::new(&dprof::CANON_TOP_LEN_US);
    let total = stmts.clone().filter(|s| !is_match_trivia(s)).count();
    if !tail || total == 0 {
        return total;
    }
    let last_void = stmts
        .clone()
        .rev()
        .find(|s| !is_match_trivia(s))
        .is_some_and(|s| matches!(s, Statement::Return(r) if r.values.is_empty()));
    let effective = total - usize::from(last_void);
    let mut len = effective;
    let mut last_two: [Option<&Statement>; 2] = [None, None];
    for (idx, s) in stmts
        .filter(|s| !is_match_trivia(s))
        .take(effective)
        .enumerate()
    {
        if idx + 1 < effective && is_foldable_guard(s) {
            return idx + 1;
        }
        last_two = [last_two[1], Some(s)];
    }
    if let [Some(Statement::If(f)), Some(last)] = last_two
        && distributes_return(f, std::slice::from_ref(last))
    {
        len -= 1;
    }
    len
}

fn stmt_anchor_key(s: &Statement) -> Option<u64> {
    use core::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    match s {
        Statement::MethodCall(m) => {
            0u8.hash(&mut h);
            m.method.hash(&mut h);
            Some(h.finish())
        }
        Statement::Call(c) => match c.value.as_ref() {
            RValue::Global(g) => {
                1u8.hash(&mut h);
                g.0.hash(&mut h);
                Some(h.finish())
            }
            _ => None,
        },
        Statement::Assign(a) if a.right.len() == 1 => match &a.right[0] {
            RValue::MethodCall(m) | RValue::Select(Select::MethodCall(m)) => {
                2u8.hash(&mut h);
                m.method.hash(&mut h);
                Some(h.finish())
            }
            RValue::Call(c) | RValue::Select(Select::Call(c)) => match c.value.as_ref() {
                RValue::Global(g) => {
                    3u8.hash(&mut h);
                    g.0.hash(&mut h);
                    Some(h.finish())
                }
                _ => None,
            },
            RValue::Index(index) => match index.right.as_ref() {
                RValue::Literal(Literal::String(key)) => {
                    4u8.hash(&mut h);
                    key.hash(&mut h);
                    Some(h.finish())
                }
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

fn unify_block(
    t: &Target,
    pat: &[Statement],
    cand: &[Statement],
    b: &mut Bindings,
) -> Result<(), ()> {
    if pat.len() != cand.len() {
        if unify_guarded_select(t, pat, cand, b).is_ok() {
            return Ok(());
        }
        return match pat.split_last() {
            Some((last, rest)) if rest.len() == cand.len() && is_elided_leaf(std::slice::from_ref(last), b) => {
                for (p, c) in rest.iter().zip(cand) {
                    unify_stmt(t, p, c, b)?;
                }
                Ok(())
            }
            Some((last, rest)) if rest.len() == cand.len() && t.kind == TKind::Value && let Some(kept) = returned_local(last, b) => {
                for (p, c) in rest.iter().zip(cand) {
                    unify_stmt(t, p, c, b)?;
                }
                match &b.result {
                    Some(result) if *result != kept => Err(()),
                    Some(_) => Ok(()),
                    None => {
                        b.result = Some(kept);
                        Ok(())
                    }
                }
            }
            Some((Statement::Return(ret), rest)) if rest.len() == cand.len() && t.kind == TKind::Value
                && let Some((at, store)) = returned_declaration(ret, rest) =>
            {
                let mut trial = b.clone();
                for (index, (p, c)) in rest.iter().zip(cand).enumerate() {
                    unify_stmt(t, if index == at { &store } else { p }, c, &mut trial)?;
                }
                *b = trial;
                Ok(())
            }
            _ if cand.len() > pat.len() && let Some(folded) = fold_site_temps(t, cand) && folded.len() == pat.len() => {
                let folded = order_stores_like(pat, &folded, b).into_owned();
                unify_statements(t, pat, &folded, b)
            }
            _ => Err(()),
        };
    }
    let cand = order_stores_like(pat, cand, b);
    unify_statements(t, pat, &cand, b)
}

const MAX_JOINT_DECLARATION: usize = 4;

fn unify_statements(t: &Target, pat: &[Statement], cand: &[Statement], b: &mut Bindings) -> Result<(), ()> {
    for (index, (p, c)) in pat.iter().zip(cand).enumerate() {
        if let (Some(pattern), Some(site)) = (bare_declaration(p), bare_declaration(c))
            && pattern.len() > 1
            && pattern.len() == site.len()
            && pattern.len() <= MAX_JOINT_DECLARATION
        {
            let ctx = t.ctx();
            let (pattern, site): (Vec<&RcLocal>, Vec<&RcLocal>) =
                (pattern.iter().filter_map(LValue::as_local).collect(), site.iter().filter_map(LValue::as_local).collect());
            for order in permutations(site.len()) {
                let mut trial = b.clone();
                if pattern.iter().zip(&order).all(|(local, &at)| unify_local(&ctx, local, site[at], &mut trial).is_ok()) {
                    let rest = order_stores_like(&pat[index + 1..], &cand[index + 1..], &trial);
                    if unify_statements(t, &pat[index + 1..], &rest, &mut trial).is_ok() {
                        *b = trial;
                        return Ok(());
                    }
                }
            }
            return Err(());
        }
        unify_stmt(t, p, c, b)?;
    }
    Ok(())
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for at in (0..=rest.len()).rev() {
            let mut order = rest.clone();
            order.insert(at, n - 1);
            out.push(order);
        }
    }
    out
}

fn order_stores_like<'a>(pat: &[Statement], cand: &'a [Statement], b: &Bindings) -> std::borrow::Cow<'a, [Statement]> {
    fn store(statement: &Statement) -> Option<(&RcLocal, &RValue)> {
        match statement {
            Statement::Assign(store) if !store.prefix && !store.parallel && !store.compound => match (store.left.as_slice(), store.right.as_slice()) {
                ([LValue::Local(local)], [value]) => Some((local, value)),
                _ => None,
            },
            _ => None,
        }
    }
    let mut out: Option<Vec<Statement>> = None;
    let mut start = 0;
    while start < pat.len().min(cand.len()) {
        let mut end = start;
        while end < pat.len().min(cand.len()) && store(&pat[end]).is_some() && store(&cand[end]).is_some() {
            end += 1;
        }
        if end - start >= 2 {
            let targets: Vec<&RcLocal> = cand[start..end].iter().filter_map(|statement| store(statement).map(|(local, _)| local)).collect();
            let independent = cand[start..end].iter().all(|statement| {
                let (_, value) = store(statement).unwrap();
                match value {
                    RValue::Literal(_) => true,
                    RValue::Local(read) => !targets.contains(&read),
                    _ => false,
                }
            });
            let order: Option<Vec<usize>> = pat[start..end]
                .iter()
                .map(|statement| {
                    let (local, _) = store(statement).unwrap();
                    let bound = b.locals.get(local)?;
                    targets.iter().position(|target| *target == bound)
                })
                .collect();
            if independent
                && let Some(order) = order
                && order.iter().collect::<FxHashSet<_>>().len() == order.len()
                && order.iter().enumerate().any(|(at, &from)| at != from)
            {
                let reordered = out.get_or_insert_with(|| cand.to_vec());
                for (at, &from) in order.iter().enumerate() {
                    reordered[start + at] = cand[start + from].clone();
                }
            }
        }
        start = end + 1;
    }
    match out {
        Some(reordered) => std::borrow::Cow::Owned(reordered),
        None => std::borrow::Cow::Borrowed(cand),
    }
}

fn fold_site_temps(t: &Target, cand: &[Statement]) -> Option<Vec<Statement>> {
    fn replace_read(value: &mut RValue, local: &RcLocal, with: &RValue) -> bool {
        if matches!(value, RValue::Local(read) if read == local) {
            *value = with.clone();
            return true;
        }
        if matches!(value, RValue::Closure(_)) {
            return false;
        }
        let mut done = false;
        value.visit_rvalues_mut(&mut |child| {
            done = replace_read(child, local, with);
            !done
        });
        done
    }
    let mut out = cand.to_vec();
    let mut folded = false;
    let mut k = 0;
    while k + 1 < out.len() {
        let temp = match &out[k] {
            Statement::Assign(declaration)
                if declaration.prefix
                    && !declaration.parallel
                    && let ([LValue::Local(local)], [value]) = (declaration.left.as_slice(), declaration.right.as_slice())
                    && !matches!(value, RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_) | RValue::Closure(_)) =>
            {
                Some((local.clone(), value.clone()))
            }
            _ => None,
        };
        if let Some((local, value)) = temp
            && matches!(out[k + 1], Statement::Assign(_) | Statement::Call(_) | Statement::MethodCall(_) | Statement::Return(_))
            && reads_once(&out[k + 1..=k + 1], &local)
            && !local_queries::reads(&out[k + 2..], &local)
            && crate::evaluation_order::can_sink(&out[k + 1], &local, &value, &|read| !t.captures.uncaptured(read))
        {
            let mut done = false;
            out[k + 1].visit_rvalues_mut(&mut |child| {
                done = replace_read(child, &local, &value);
                !done
            });
            if done {
                out.remove(k);
                folded = true;
                continue;
            }
        }
        k += 1;
    }
    folded.then_some(out)
}

fn returns_as_stores(stmts: &[Statement], result: &RcLocal) -> Option<Vec<Statement>> {
    stmts
        .iter()
        .map(|statement| match statement {
            Statement::Return(ret) => match ret.values.as_slice() {
                [value] => Some(Assign::new(vec![LValue::Local(result.clone())], vec![value.clone()]).into()),
                _ => None,
            },
            Statement::If(branch) => Some(
                If::new(
                    branch.condition.clone(),
                    Block(returns_as_stores(&branch.then_block.lock().0, result)?),
                    Block(returns_as_stores(&branch.else_block.lock().0, result)?),
                )
                .into(),
            ),
            other if statement_has_return(other) => None,
            other => Some(other.clone()),
        })
        .collect()
}

const GUARDED_TAIL_LEAD: usize = 4;

fn guarded_tail(stmts: &[Statement], i: usize) -> Option<(Vec<Statement>, Return)> {
    let at = (i..stmts.len().min(i + 1 + GUARDED_TAIL_LEAD)).find(|&at| matches!(stmts[at], Statement::If(_)))?;
    let Statement::If(branch) = &stmts[at] else { return None };
    let Some(Statement::Return(last)) = stmts.last() else { return None };
    if stmts.len() < at + 3 || !branch.else_block.lock().0.is_empty() {
        return None;
    }
    let then_block = branch.then_block.lock().0.clone();
    let Some((Statement::Return(guard), arm)) = then_block.split_last() else { return None };
    if guard.values.len() != last.values.len() || !guard.values.iter().zip(&last.values).all(|(a, b)| rvalue_exact_eq(a, b)) {
        return None;
    }
    let rest = stmts[at + 1..stmts.len() - 1].to_vec();
    let mut window = stmts[i..at].to_vec();
    window.push(If::new(branch.condition.clone(), Block(arm.to_vec()), Block(rest)).into());
    let mut declared = FxHashSet::default();
    collect_declared_locals(&window, &mut declared);
    if last.values.iter().any(|value| value.values_read().iter().any(|read| declared.contains(*read))) {
        return None;
    }
    Some((window, last.clone()))
}

fn stable_table(value: &RValue, named: bool, stable: &dyn Fn(&RValue) -> bool) -> bool {
    match value {
        RValue::Table(table) => table.0.iter().all(|(key, value)| {
            (matches!(key, Some(RValue::Literal(_))) || key.is_none() && !named)
                && (stable(value) || stable_table(value, false, stable))
        }),
        _ => false,
    }
}

fn names_parameter(stmts: &[Statement], param: &RcLocal) -> bool {
    fn gives(value: &RValue, param: &RcLocal) -> bool {
        match value {
            RValue::Local(local) => local == param,
            RValue::Binary(binary) if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) => {
                gives(&binary.left, param) || gives(&binary.right, param)
            }
            RValue::IfExpression(select) => gives(&select.then_value, param) || gives(&select.else_value, param),
            _ => false,
        }
    }
    stmts.iter().any(|statement| match statement {
        Statement::Assign(assign) => {
            assign.left.iter().any(|left| left.as_local().is_some()) && assign.right.iter().any(|value| gives(value, param))
        }
        Statement::Return(ret) => ret.values.iter().any(|value| gives(value, param)),
        other => nested_blocks(other).iter().any(|block| names_parameter(&block.lock().0, param)),
    })
}

fn bare_declaration(statement: &Statement) -> Option<&[LValue]> {
    match statement {
        Statement::Assign(declaration)
            if declaration.prefix && declaration.right.is_empty() && declaration.left.iter().all(|left| matches!(left, LValue::Local(_))) =>
        {
            Some(&declaration.left)
        }
        _ => None,
    }
}

fn unify_guarded_select(t: &Target, pat: &[Statement], cand: &[Statement], b: &mut Bindings) -> Result<(), ()> {
    let ([Statement::Assign(declaration), guard @ Statement::If(branch)], [Statement::If(site)]) = (pat, cand) else {
        return Err(());
    };
    let ([LValue::Local(local)], [RValue::Binary(select)]) = (declaration.left.as_slice(), declaration.right.as_slice()) else {
        return Err(());
    };
    if t.kind != TKind::Value || !t.single_valued || t.orphan.is_some()
        || !declaration.prefix || declaration.parallel || declaration.compound
        || select.operation != BinaryOperation::And || !t.locals.contains(local)
        || !matches!(&branch.condition, RValue::Local(read) if read == local)
        || !t.captures.unique_function_bodies() || !t.captures.uncaptured(local)
        || !t.captures.never_reassigned(local)
    { return Err(()); }
    if !charge_window(t, cand) || !t.search.spend(t.pat_nodes)
        || !value_leaf_shape(pat)
        || reads_local(&select.left, local) || reads_local(&select.right, local)
    { return Err(()); }
    let then = site.then_block.lock();
    let [Statement::Assign(site_declaration), site_guard @ Statement::If(site_branch)] = then.0.as_slice() else {
        return Err(());
    };
    let ([LValue::Local(site_local)], [site_value]) = (site_declaration.left.as_slice(), site_declaration.right.as_slice()) else {
        return Err(());
    };
    if !site_declaration.prefix || site_declaration.parallel || site_declaration.compound
        || !matches!(&site_branch.condition, RValue::Local(read) if read == site_local)
        || !t.captures.uncaptured(site_local) || !t.captures.never_reassigned(site_local)
        || reads_local(&site.condition, site_local) || reads_local(site_value, site_local)
    { return Err(()); }
    {
        let otherwise = branch.else_block.lock();
        if !matches!(otherwise.0.as_slice(), [Statement::Return(ret)] if matches!(ret.values.as_slice(), [RValue::Literal(_)])) {
            return Err(());
        }
    }
    let mut trial = b.clone();
    let ctx = t.ctx();
    unify_rvalue(&ctx, &select.left, &site.condition, &mut trial)?;
    let declaration = Statement::Assign(Assign { right: vec![select.right.as_ref().clone()], ..declaration.clone() });
    unify_assignment(t, &ctx, &declaration, site_declaration, true, &mut trial)?;
    unify_stmt(t, guard, site_guard, &mut trial)?;
    unify_block(t, &branch.else_block.lock().0, &site.else_block.lock().0, &mut trial)?;
    *b = trial;
    Ok(())
}

fn returned_local(statement: &Statement, b: &Bindings) -> Option<RcLocal> {
    match statement {
        Statement::Return(ret) => match ret.values.as_slice() {
            [RValue::Local(local)] => b.locals.get(local).cloned(),
            _ => None,
        },
        _ => None,
    }
}

fn returned_declaration(ret: &Return, rest: &[Statement]) -> Option<(usize, Statement)> {
    let [RValue::Local(returned)] = ret.values.as_slice() else { return None };
    let at = rest.iter().position(|statement| {
        matches!(statement, Statement::Assign(declaration) if declaration.prefix && matches!(declaration.left.as_slice(), [LValue::Local(local)] if local == returned))
    })?;
    let Statement::Assign(declaration) = &rest[at] else { unreachable!() };
    let after = &rest[at + 1..];
    if declaration.parallel || declaration.compound || declaration.right.len() != 1
        || local_queries::reads(after, returned) || local_queries::writes(after, returned) || block_has_return(after)
    {
        return None;
    }
    Some((at, Return::new(declaration.right.clone()).into()))
}

fn is_elided_leaf(pat: &[Statement], b: &Bindings) -> bool {
    matches!(pat, [Statement::Return(ret)]
        if match ret.values.as_slice() {
            [RValue::Local(param)] => b.elide.as_ref() == Some(param),
            [RValue::Literal(Literal::Nil)] => b.elide_nil,
            _ => false,
        })
}

fn unify_stmt(t: &Target, p: &Statement, c: &Statement, b: &mut Bindings) -> Result<(), ()> {
    let ctx = t.ctx();
    match (p, c) {
        (Statement::Assign(_) | Statement::Return(_), Statement::Assign(ca)) => unify_assignment(t, &ctx, p, ca, ca.prefix, b),
        (Statement::Call(pc), Statement::Call(cc)) => unify_call(&ctx, pc, cc, b),
        (Statement::MethodCall(pm), Statement::MethodCall(cm)) => unify_method(&ctx, pm, cm, b),
        (Statement::If(pf), Statement::If(cf)) => {
            let mut bd = b.clone();
            let direct = unify_rvalue(&ctx, &pf.condition, &cf.condition, &mut bd)
                .and_then(|_| {
                    unify_block(t, &pf.then_block.lock().0, &cf.then_block.lock().0, &mut bd)
                })
                .and_then(|_| {
                    unify_block(t, &pf.else_block.lock().0, &cf.else_block.lock().0, &mut bd)
                });
            if direct.is_ok() {
                *b = bd;
                return Ok(());
            }
            if cond_exact_invertible(&cf.condition) {
                let mut bf = b.clone();
                let flipped = unify_rvalue(&ctx, &pf.condition, &negate_canon(cf.condition.clone()), &mut bf)
                    .and_then(|_| unify_block(t, &pf.then_block.lock().0, &cf.else_block.lock().0, &mut bf))
                    .and_then(|_| unify_block(t, &pf.else_block.lock().0, &cf.then_block.lock().0, &mut bf));
                if flipped.is_ok() {
                    *b = bf;
                    return Ok(());
                }
            }
            let reduced = pf.condition.clone().reduce_condition();
            let mut br = b.clone();
            let direct = unify_rvalue(&ctx, &reduced, &cf.condition.clone().reduce_condition(), &mut br)
                .and_then(|_| unify_block(t, &pf.then_block.lock().0, &cf.then_block.lock().0, &mut br))
                .and_then(|_| unify_block(t, &pf.else_block.lock().0, &cf.else_block.lock().0, &mut br));
            if direct.is_ok() {
                *b = br;
                return Ok(());
            }
            let negated = Unary::new(cf.condition.clone(), UnaryOperation::Not).reduce_condition();
            if let Some((joined, inner, others)) = guard_chain(pf) {
                let joined = joined.reduce_condition();
                let site_condition = cf.condition.clone().reduce_condition();
                for (condition, then_block, else_block) in [(&site_condition, &cf.then_block, &cf.else_block), (&negated, &cf.else_block, &cf.then_block)] {
                    let mut bg = b.clone();
                    let joined_ok = unify_rvalue(&ctx, &joined, condition, &mut bg)
                        .and_then(|_| unify_block(t, &inner, &then_block.lock().0, &mut bg))
                        .and_then(|_| others.iter().try_for_each(|other| unify_block(t, other, &else_block.lock().0, &mut bg)));
                    if joined_ok.is_ok() {
                        *b = bg;
                        return Ok(());
                    }
                }
            }
            unify_rvalue(&ctx, &reduced, &negated, b)?;
            unify_block(t, &pf.then_block.lock().0, &cf.else_block.lock().0, b)?;
            unify_block(t, &pf.else_block.lock().0, &cf.then_block.lock().0, b)
        }
        (Statement::While(pw), Statement::While(cw)) => {
            unify_rvalue(&ctx, &pw.condition, &cw.condition, b)?;
            unify_block(t, &pw.block.lock().0, &cw.block.lock().0, b)
        }
        (Statement::Repeat(pr), Statement::Repeat(cr)) => {
            unify_rvalue(&ctx, &pr.condition, &cr.condition, b)?;
            unify_block(t, &pr.block.lock().0, &cr.block.lock().0, b)
        }
        (Statement::NumericFor(pn), Statement::NumericFor(cn)) => {
            unify_rvalue(&ctx, &pn.initial, &cn.initial, b)?;
            unify_rvalue(&ctx, &pn.limit, &cn.limit, b)?;
            unify_rvalue(&ctx, &pn.step, &cn.step, b)?;
            unify_local(&ctx, &pn.counter, &cn.counter, b)?;
            unify_block(t, &pn.block.lock().0, &cn.block.lock().0, b)
        }
        (Statement::GenericFor(pg), Statement::GenericFor(cg)) => {
            if pg.res_locals.len() != cg.res_locals.len() || pg.right.len() != cg.right.len() {
                return Err(());
            }
            for (pl, cl) in pg.res_locals.iter().zip(&cg.res_locals) {
                unify_local(&ctx, pl, cl, b)?;
            }
            for (pr, cr) in pg.right.iter().zip(&cg.right) {
                unify_rvalue(&ctx, pr, cr, b)?;
            }
            unify_block(t, &pg.block.lock().0, &cg.block.lock().0, b)
        }
        (Statement::Return(pr), Statement::Return(cr)) => match (pr.values.as_slice(), cr.values.as_slice()) {
            ([], []) => Ok(()),
            ([pattern], [site]) if t.loop_exit_at.is_some() || b.loop_exits => unify_returned_value(&ctx, pattern, site, b),
            ([pattern], [site]) if b.returning => {
                if t.pat.len() == 1 && returned_text(pattern, site) {
                    return Err(());
                }
                unify_rvalue(&ctx, pattern, site, b)
            }
            _ => Err(()),
        },
        (Statement::Break(_), Statement::Break(_)) => Ok(()),
        (Statement::Continue(_), Statement::Continue(_)) => Ok(()),
        (Statement::SetList(ps), Statement::SetList(cs)) => {
            if ps.index != cs.index || ps.values.len() != cs.values.len() {
                return Err(());
            }
            unify_local(&ctx, &ps.object_local, &cs.object_local, b)?;
            for (x, y) in ps.values.iter().zip(&cs.values) {
                unify_rvalue(&ctx, x, y, b)?;
            }
            match (&ps.tail, &cs.tail) {
                (Some(x), Some(y)) => unify_rvalue(&ctx, x, y, b),
                (None, None) => Ok(()),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn unify_assignment(t: &Target, ctx: &MatchCtx, p: &Statement, ca: &Assign, prefix: bool, b: &mut Bindings) -> Result<(), ()> {
    match p {
        Statement::Assign(pa) => {
            if pa.left.len() != ca.left.len()
                || pa.right.len() != ca.right.len()
                || pa.parallel != ca.parallel
                || pa.prefix != prefix
                || pa.compound != ca.compound
            {
                return Err(());
            }
            for (pl, cl) in pa.left.iter().zip(&ca.left) {
                unify_lvalue(ctx, pl, cl, b)?;
            }
            if let ([LValue::Local(binder)], [RValue::Closure(pattern)], [RValue::Closure(site)]) =
                (pa.left.as_slice(), pa.right.as_slice(), ca.right.as_slice())
                && t.private_closure(binder)
            {
                return unify_closure(ctx, pattern, site, true, b);
            }
            let spread = pa.left.len() > pa.right.len();
            for (index, (pr, cr)) in pa.right.iter().zip(&ca.right).enumerate() {
                if spread && index + 1 == pa.right.len() {
                    unify_rvalue(ctx, pr, cr, b)?;
                } else {
                    unify_returned_value(ctx, pr, cr, b)?;
                }
            }
            Ok(())
        }
        Statement::Return(pr)
            if t.kind == TKind::Value
                && pr.values.len() == 1
                && ca.left.len() == 1
                && ca.right.len() == 1
                && !prefix
                && !ca.parallel
                && !ca.compound =>
        {
            let r = match &ca.left[0] {
                LValue::Local(r) => r,
                _ => return Err(()),
            };
            match &b.result {
                Some(prev) if prev == r => {}
                Some(_) => return Err(()),
                None => b.result = Some(r.clone()),
            }
            if t.pat.len() == 1 && returned_text(&pr.values[0], &ca.right[0]) {
                return Err(());
            }
            unify_returned_value(ctx, &pr.values[0], &ca.right[0], b)
        }
        _ => Err(()),
    }
}

fn unify_returned_value(ctx: &MatchCtx, pattern: &RValue, site: &RValue, b: &mut Bindings) -> Result<(), ()> {
    match (pattern, site) {
        (RValue::Call(x), RValue::Select(Select::Call(y))) | (RValue::Select(Select::Call(x)), RValue::Call(y)) => {
            unify_call(ctx, x, y, b)
        }
        (RValue::MethodCall(x), RValue::Select(Select::MethodCall(y)))
        | (RValue::Select(Select::MethodCall(x)), RValue::MethodCall(y)) => unify_method(ctx, x, y, b),
        (pattern, site) => unify_rvalue(ctx, pattern, site, b),
    }
}

fn returned_text(pattern: &RValue, site: &RValue) -> bool {
    matches!(site, RValue::Literal(Literal::String(_))) && !matches!(pattern, RValue::Literal(_) | RValue::Local(_))
}

pub(crate) fn unify_lvalue(
    ctx: &MatchCtx,
    p: &LValue,
    c: &LValue,
    b: &mut Bindings,
) -> Result<(), ()> {
    match (p, c) {
        (LValue::Local(pl), LValue::Local(cl)) => unify_local(ctx, pl, cl, b),
        (LValue::Global(a), LValue::Global(d)) => {
            if a == d {
                Ok(())
            } else {
                Err(())
            }
        }
        (LValue::Index(a), LValue::Index(d)) => {
            unify_rvalue(ctx, &a.left, &d.left, b)?;
            unify_rvalue(ctx, &a.right, &d.right, b)
        }
        _ => Err(()),
    }
}

fn guard_chain(branch: &If) -> Option<(RValue, Vec<Statement>, Vec<Vec<Statement>>)> {
    let mut conditions = vec![branch.condition.clone()];
    let mut others = vec![branch.else_block.lock().0.clone()];
    let mut inner = branch.then_block.lock().0.clone();
    while let [Statement::If(nested)] = inner.as_slice() {
        conditions.push(nested.condition.clone());
        others.push(nested.else_block.lock().0.clone());
        let next = nested.then_block.lock().0.clone();
        inner = next;
    }
    if conditions.len() < 2 {
        return None;
    }
    let last = conditions.pop().unwrap();
    let joined = conditions.into_iter().rev().fold(last, |right, left| RValue::Binary(Binary::new(left, right, BinaryOperation::And)));
    Some((joined, inner, others))
}

fn truth_select(value: &RValue) -> Option<&RValue> {
    let RValue::Binary(or) = value else { return None };
    let RValue::Binary(and) = or.left.as_ref() else { return None };
    (or.operation == BinaryOperation::Or
        && and.operation == BinaryOperation::And
        && matches!(and.right.as_ref(), RValue::Literal(Literal::Boolean(true)))
        && matches!(or.right.as_ref(), RValue::Literal(Literal::Boolean(false))))
    .then_some(and.left.as_ref())
}

/// Structural expression unifier. Treats `ctx.params` as bind-once holes
/// (mapping each callee parameter to one caller argument expression) and
/// `ctx.locals` as an injective callee-local renaming; everything else (globals,
/// literals bit for bit, operators, method/field names, upvalues by
/// `RcLocal` identity) must match EXACTLY — no commutativity, associativity, or
/// boolean rewriting. Shared by the statement de-inliner and the §7 expression
/// de-inliner (`crate::expr_deinline`).
pub(crate) fn unify_rvalue(
    ctx: &MatchCtx,
    p: &RValue,
    c: &RValue,
    b: &mut Bindings,
) -> Result<(), ()> {
    if matches!(c, RValue::Binary(concat) if concat.operation == BinaryOperation::Concat)
        && let Some(text) = joined_text(c)
    {
        let mut joined = b.clone();
        if unify_rvalue(ctx, p, &RValue::Literal(Literal::String(text)), &mut joined).is_ok() {
            *b = joined;
            return Ok(());
        }
    }
    if let RValue::Local(pl) = p {
        if ctx.params.contains(pl) {
            if let Some(prev) = b.params.get(pl) {
                return if rvalue_exact_eq(prev, c) && !is_identity_producing(c) {
                    b.truths.retain(|param| param != pl);
                    Ok(())
                } else {
                    Err(())
                };
            }
            if matches!(c, RValue::Closure(_)) && !ctx.statement {
                return Err(());
            }
            // Argument hoist-safety (side effects / value stability) is enforced
            // statement pass; the arg-safety gate for the expression pass).
            b.params.insert(pl.clone(), c.clone());
            return Ok(());
        }
        if ctx.locals.contains(pl) {
            return match c {
                RValue::Local(cl) => unify_local(ctx, pl, cl, b),
                _ => Err(()),
            };
        }
        return match c {
            RValue::Local(cl) if cl == pl => Ok(()),
            _ => Err(()),
        };
    }
    if (ctx.fold.is_some() || ctx.statement)
        && let Some((param, positive, then_arm, else_arm)) = parameter_select(p, ctx.params)
        && (ctx.fold.is_some() || ![then_arm, else_arm].iter().any(|arm| matches!(arm, RValue::Local(local) if ctx.params.contains(local))))
        && !matches!(c, RValue::Binary(or) if or.operation == BinaryOperation::Or
            && matches!(or.left.as_ref(), RValue::Binary(and) if and.operation == BinaryOperation::And))
    {
        let mut trial = b.clone();
        let taken = if unify_returned_value(ctx, else_arm, c, &mut trial).is_ok() {
            false
        } else if let RValue::Binary(or) = c
            && or.operation == BinaryOperation::Or
            && {
                trial = b.clone();
                unify_returned_value(ctx, then_arm, &or.left, &mut trial).is_ok()
                    && unify_returned_value(ctx, else_arm, &or.right, &mut trial).is_ok()
            }
        {
            true
        } else {
            return Err(());
        };
        let truth = taken == positive;
        match trial.params.get(param) {
            Some(RValue::Literal(literal)) if crate::select_value::known_truthy(&RValue::Literal(literal.clone())) == truth => {}
            Some(_) => return Err(()),
            None => {
                trial.params.insert(param.clone(), RValue::Literal(if truth { Literal::Boolean(true) } else { Literal::Nil }));
                trial.truths.push(param.clone());
            }
        }
        trial.truth_folded = true;
        *b = trial;
        return Ok(());
    }
    if ctx.statement && let Some(unified) = unify_default(ctx, p, c, b) {
        return unified;
    }
    match (p, c) {
        (RValue::Unary(not), site) if not.operation == UnaryOperation::Not && let Some(truth) = truth_select(site) => {
            return unify_rvalue(ctx, &p.clone().reduce_condition(), &truth.clone().reduce_condition(), b);
        }
        (pattern, RValue::Unary(not)) if not.operation == UnaryOperation::Not && let Some(truth) = truth_select(pattern) => {
            return unify_rvalue(ctx, &truth.clone().reduce_condition(), &c.clone().reduce_condition(), b);
        }
        _ => {}
    }
    if ctx.statement && let Some(unified) = text::unify(ctx, p, c, b) {
        return unified;
    }
    if let Some(helpers) = ctx.fold
        && !matches!(p, RValue::Literal(_))
        && let Some(value) = site_number(c, helpers)
        && fold::foldable(p, &|local| ctx.params.contains(local), helpers)
        && ctx.params.iter().any(|param| fold::reads(p, param) > 0)
    {
        b.equations.push((p.clone(), Literal::Number(value)));
        return Ok(());
    }
    if ctx.fold.is_some()
        && text_concat(p)
        && let RValue::Literal(text @ Literal::String(_)) = c
        && fold::foldable(p, &|local| ctx.params.contains(local), ctx.fold.unwrap())
        && ctx.params.iter().any(|param| fold::reads(p, param) > 0)
    {
        b.equations.push((p.clone(), text.clone()));
        return Ok(());
    }
    match (p, c) {
        (RValue::Global(a), RValue::Global(d)) => {
            if a == d {
                Ok(())
            } else {
                Err(())
            }
        }
        (RValue::Literal(a), RValue::Literal(d)) => {
            if a == d {
                Ok(())
            } else {
                Err(())
            }
        }
        (RValue::Index(a), RValue::Index(d)) => {
            unify_rvalue(ctx, &a.left, &d.left, b)?;
            unify_rvalue(ctx, &a.right, &d.right, b)
        }
        (RValue::Unary(a), RValue::Unary(d)) => {
            if a.operation == d.operation {
                unify_rvalue(ctx, &a.value, &d.value, b)
            } else {
                Err(())
            }
        }
        (RValue::Binary(a), RValue::Binary(d)) => {
            use BinaryOperation::*;
            let simple = |value: &RValue| matches!(value, RValue::Local(_) | RValue::Literal(_));
            fn constant(ctx: &MatchCtx, value: &RValue) -> bool {
                match value {
                    RValue::Literal(_) => true,
                    RValue::Local(local) => ctx.params.contains(local),
                    RValue::Binary(binary) if matches!(binary.operation, And | Or) => constant(ctx, &binary.left) && constant(ctx, &binary.right),
                    _ => false,
                }
            }
            if a.operation == d.operation {
                unify_rvalue(ctx, &a.left, &d.left, b)?;
                unify_rvalue(ctx, &a.right, &d.right, b)
            } else if matches!((a.operation, d.operation), (LessThan, GreaterThan) | (GreaterThan, LessThan)
                | (LessThanOrEqual, GreaterThanOrEqual) | (GreaterThanOrEqual, LessThanOrEqual))
                && ([&a.left, &a.right, &d.left, &d.right].into_iter().all(|operand| simple(operand))
                    || ctx.statement && [&a.left, &a.right].into_iter().any(|operand| constant(ctx, operand))
                        && [&d.left, &d.right].into_iter().any(|operand| matches!(operand.as_ref(), RValue::Literal(_))))
            {
                unify_rvalue(ctx, &a.left, &d.right, b)?;
                unify_rvalue(ctx, &a.right, &d.left, b)
            } else {
                Err(())
            }
        }
        (RValue::IfExpression(a), RValue::IfExpression(d)) => {
            unify_rvalue(ctx, &a.condition, &d.condition, b)?;
            unify_rvalue(ctx, &a.then_value, &d.then_value, b)?;
            unify_rvalue(ctx, &a.else_value, &d.else_value, b)
        }
        (RValue::Call(a), RValue::Call(d)) => unify_call(ctx, a, d, b),
        (RValue::MethodCall(a), RValue::MethodCall(d)) => unify_method(ctx, a, d, b),
        (RValue::Table(a), RValue::Table(d)) => unify_table(ctx, a, d, b),
        (RValue::Closure(a), RValue::Closure(d)) => unify_closure(ctx, a, d, false, b),
        (RValue::VarArg(_), RValue::VarArg(_)) => Ok(()),
        (RValue::Select(a), RValue::Select(d)) => unify_select(ctx, a, d, b),
        _ => Err(()),
    }
}

fn unify_default(ctx: &MatchCtx, p: &RValue, c: &RValue, b: &mut Bindings) -> Option<Result<(), ()>> {
    let RValue::Binary(binary) = p else { return None };
    let or = match binary.operation {
        BinaryOperation::Or => true,
        BinaryOperation::And => false,
        _ => return None,
    };
    let RValue::Local(param) = binary.left.as_ref() else { return None };
    let parameter = |value: &RValue| matches!(value, RValue::Local(local) if ctx.params.contains(local));
    if !ctx.params.contains(param) || parameter(&binary.right) || matches!(c, RValue::Binary(site) if site.operation == binary.operation) {
        return None;
    }
    let truthy = match b.params.get(param) {
        Some(value @ RValue::Literal(_)) => Some(crate::select_value::known_truthy(value)),
        Some(_) => return Some(Err(())),
        None => None,
    };
    b.folded = true;
    let itself = |b: &mut Bindings| match c {
        RValue::Literal(_) if crate::select_value::known_truthy(c) == or => unify_rvalue(ctx, &binary.left, c, b),
        _ => Err(()),
    };
    if truthy == Some(or) {
        return Some(itself(b));
    }
    let mut trial = b.clone();
    if unify_returned_value(ctx, &binary.right, c, &mut trial).is_ok() {
        match trial.params.get(param) {
            Some(value @ RValue::Literal(_)) if crate::select_value::known_truthy(value) != or => {}
            Some(_) => return Some(Err(())),
            None => {
                trial.params.insert(param.clone(), RValue::Literal(if or { Literal::Nil } else { Literal::Boolean(true) }));
                trial.truths.push(param.clone());
            }
        }
        *b = trial;
        return Some(Ok(()));
    }
    Some(if truthy.is_none() { itself(b) } else { Err(()) })
}

fn site_number(value: &RValue, helpers: &fold::PureHelpers) -> Option<f64> {
    match value {
        RValue::Literal(Literal::Number(number)) => Some(*number),
        RValue::Call(call) | RValue::Select(Select::Call(call))
            if matches!(call.value.as_ref(), RValue::Local(_)) && fold::foldable(value, &|_| false, helpers) =>
        {
            match fold::evaluate(value, &|_| None, helpers)? {
                fold::Value::Number(number) => Some(number),
                _ => None,
            }
        }
        _ => None,
    }
}

fn unify_closure(
    ctx: &MatchCtx,
    pattern: &Closure,
    candidate: &Closure,
    private: bool,
    bindings: &mut Bindings,
) -> Result<(), ()> {
    let same_function = Arc::ptr_eq(&pattern.function.0, &candidate.function.0);
    let (pattern_proto, pattern_shared) = {
        let function = pattern.function.0.lock();
        (function.bytecode_proto_id, function.closure_constant.is_some())
    };
    let (candidate_proto, candidate_shared) = if same_function {
        (pattern_proto, pattern_shared)
    } else {
        let function = candidate.function.0.lock();
        (function.bytecode_proto_id, function.closure_constant.is_some())
    };
    if (pattern_shared || candidate_shared) && !private {
        return Err(());
    }
    if !same_function && (pattern_proto.is_none() || pattern_proto != candidate_proto) {
        return Err(());
    }

    if pattern.upvalues.len() != candidate.upvalues.len() {
        return Err(());
    }
    for (pattern_upvalue, candidate_upvalue) in pattern.upvalues.iter().zip(&candidate.upvalues) {
        let (pattern_local, candidate_local) = match (pattern_upvalue, candidate_upvalue) {
            (Upvalue::Copy(pattern), Upvalue::Copy(candidate))
            | (Upvalue::Ref(pattern), Upvalue::Ref(candidate)) => (pattern, candidate),
            (Upvalue::Ref(pattern), Upvalue::Copy(candidate))
                if pattern == candidate
                    && !ctx.params.contains(pattern)
                    && !ctx.locals.contains(pattern)
                    && ctx.captures.is_some_and(|captures| captures.never_reassigned(pattern)) =>
            {
                (pattern, candidate)
            }
            _ => return Err(()),
        };
        let kept = |local| ctx.captures.and_then(|captures| captures.kept_constant(local));
        let candidate = match (kept(pattern_local), kept(candidate_local)) {
            (None, constant) => constant.map_or_else(|| candidate_local.clone().into(), |constant| constant.clone().into()),
            (Some(pattern), Some(candidate)) if rvalue_exact_eq(&pattern.clone().into(), &candidate.clone().into()) => continue,
            (Some(_), _) => return Err(()),
        };
        unify_rvalue(ctx, &RValue::Local(pattern_local.clone()), &candidate, bindings)?;
    }
    Ok(())
}

fn spreads_into_parameter(ctx: &MatchCtx, pattern: Option<&RValue>, candidate: Option<&RValue>) -> bool {
    matches!(pattern, Some(RValue::Local(p)) if ctx.params.contains(p))
        && matches!(candidate, Some(RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_)))
}

pub(crate) fn unify_call(ctx: &MatchCtx, a: &Call, d: &Call, b: &mut Bindings) -> Result<(), ()> {
    if !a.same_execution(d) || a.arguments.len() != d.arguments.len()
        || spreads_into_parameter(ctx, a.arguments.last(), d.arguments.last()) {
        return Err(());
    }
    let literal = |value: &RValue| matches!(value, RValue::Literal(_));
    if fold::specialization_folds(d) && d.arguments.iter().all(literal) && !a.arguments.iter().all(literal) {
        return Err(());
    }
    unify_rvalue(ctx, &a.value, &d.value, b)?;
    let only_calls = ctx.captures.is_some_and(|captures| captures.constant_import(&a.value)) && calls_its_callback(&a.value);
    for (x, y) in a.arguments.iter().zip(&d.arguments) {
        match (x, y) {
            (RValue::Closure(x), RValue::Closure(y)) if only_calls => unify_closure(ctx, x, y, true, b)?,
            _ => unify_rvalue(ctx, x, y, b)?,
        }
    }
    Ok(())
}

fn calls_its_callback(value: &RValue) -> bool {
    match value {
        RValue::Global(global) => matches!(global.0.as_slice(), b"pcall" | b"xpcall"),
        RValue::Index(index) => matches!((index.left.as_ref(), index.right.as_ref()),
            (RValue::Global(library), RValue::Literal(Literal::String(member))) if matches!((library.0.as_slice(), member.as_slice()),
                (b"table", b"sort") | (b"string", b"gsub") | (b"task", b"spawn" | b"defer" | b"delay") | (b"coroutine", b"wrap"))),
        _ => false,
    }
}

fn unify_method(
    ctx: &MatchCtx,
    a: &MethodCall,
    d: &MethodCall,
    b: &mut Bindings,
) -> Result<(), ()> {
    if a.method != d.method
        || a.arguments.len() != d.arguments.len()
        || spreads_into_parameter(ctx, a.arguments.last(), d.arguments.last())
    {
        return Err(());
    }
    unify_rvalue(ctx, &a.value, &d.value, b)?;
    for (x, y) in a.arguments.iter().zip(&d.arguments) {
        unify_rvalue(ctx, x, y, b)?;
    }
    Ok(())
}

fn unify_table(ctx: &MatchCtx, a: &Table, d: &Table, b: &mut Bindings) -> Result<(), ()> {
    fn last_item(table: &Table) -> Option<&RValue> {
        match table.0.last() {
            Some((None, value)) => Some(value),
            _ => None,
        }
    }
    if a.0.len() != d.0.len() || spreads_into_parameter(ctx, last_item(a), last_item(d)) {
        return Err(());
    }
    for ((ak, av), (dk, dv)) in a.0.iter().zip(&d.0) {
        match (ak, dk) {
            (Some(x), Some(y)) => unify_rvalue(ctx, x, y, b)?,
            (None, None) => {}
            _ => return Err(()),
        }
        unify_rvalue(ctx, av, dv, b)?;
    }
    crate::compatible_table_layouts(a, d).then_some(()).ok_or(())
}

fn unify_select(ctx: &MatchCtx, a: &Select, d: &Select, b: &mut Bindings) -> Result<(), ()> {
    match (a, d) {
        (Select::Call(x), Select::Call(y)) => unify_call(ctx, x, y, b),
        (Select::MethodCall(x), Select::MethodCall(y)) => unify_method(ctx, x, y, b),
        (Select::VarArg(_), Select::VarArg(_)) => Ok(()),
        _ => Err(()),
    }
}

pub(crate) fn unify_local(
    ctx: &MatchCtx,
    pl: &RcLocal,
    cl: &RcLocal,
    b: &mut Bindings,
) -> Result<(), ()> {
    if ctx.locals.contains(pl) {
        if let Some(prev) = b.locals.get(pl) {
            return if prev == cl { Ok(()) } else { Err(()) };
        }
        if let Some(other) = b.locals_rev.get(cl) {
            if other != pl {
                return Err(());
            }
        }
        b.locals.insert(pl.clone(), cl.clone());
        b.locals_rev.insert(cl.clone(), pl.clone());
        return Ok(());
    }
    if pl == cl { Ok(()) } else { Err(()) }
}

/// Structural equality for the correctness gates: literals bit for bit, and
/// closures by `Function` pointer identity only — two `{}`/closures are distinct values and must never
/// be treated as equal by structure. Use this anywhere a gate's soundness depends
/// on two reconstructed expressions being the SAME value (return-folding,
/// repeated-argument consistency, recorded-site agreement).
pub(crate) fn rvalue_exact_eq(a: &RValue, b: &RValue) -> bool {
    match (a, b) {
        (RValue::Local(x), RValue::Local(y)) => x == y,
        (RValue::Global(x), RValue::Global(y)) => x == y,
        (RValue::Literal(x), RValue::Literal(y)) => x == y,
        (RValue::VarArg(_), RValue::VarArg(_)) => true,
        (RValue::Unary(x), RValue::Unary(y)) => {
            x.operation == y.operation && rvalue_exact_eq(&x.value, &y.value)
        }
        (RValue::Binary(x), RValue::Binary(y)) => {
            x.operation == y.operation
                && rvalue_exact_eq(&x.left, &y.left)
                && rvalue_exact_eq(&x.right, &y.right)
        }
        (RValue::Index(x), RValue::Index(y)) => {
            rvalue_exact_eq(&x.left, &y.left) && rvalue_exact_eq(&x.right, &y.right)
        }
        (RValue::IfExpression(x), RValue::IfExpression(y)) => {
            rvalue_exact_eq(&x.condition, &y.condition)
                && rvalue_exact_eq(&x.then_value, &y.then_value)
                && rvalue_exact_eq(&x.else_value, &y.else_value)
        }
        (RValue::Call(x), RValue::Call(y)) => {
            x.same_execution(y) && call_exact_eq(&x.value, &x.arguments, &y.value, &y.arguments)
        }
        (RValue::MethodCall(x), RValue::MethodCall(y)) => {
            x.method == y.method && call_exact_eq(&x.value, &x.arguments, &y.value, &y.arguments)
        }
        (RValue::Table(x), RValue::Table(y)) => {
            crate::compatible_table_layouts(x, y) && x.0.len() == y.0.len()
                && x.0.iter().zip(&y.0).all(|((kx, vx), (ky, vy))| {
                    (match (kx, ky) {
                        (Some(kx), Some(ky)) => rvalue_exact_eq(kx, ky),
                        (None, None) => true,
                        _ => false,
                    }) && rvalue_exact_eq(vx, vy)
                })
        }
        (RValue::Closure(x), RValue::Closure(y)) => {
            Arc::as_ptr(&x.function.0) == Arc::as_ptr(&y.function.0) && x.upvalues == y.upvalues
        }
        (RValue::Select(x), RValue::Select(y)) => match (x, y) {
            (Select::Call(x), Select::Call(y)) => {
                x.same_execution(y) && call_exact_eq(&x.value, &x.arguments, &y.value, &y.arguments)
            }
            (Select::MethodCall(x), Select::MethodCall(y)) => {
                x.method == y.method
                    && call_exact_eq(&x.value, &x.arguments, &y.value, &y.arguments)
            }
            (Select::VarArg(_), Select::VarArg(_)) => true,
            _ => false,
        },
        _ => false,
    }
}

fn call_exact_eq(av: &RValue, aa: &[RValue], bv: &RValue, ba: &[RValue]) -> bool {
    rvalue_exact_eq(av, bv)
        && aa.len() == ba.len()
        && aa.iter().zip(ba).all(|(p, q)| rvalue_exact_eq(p, q))
}

fn reads_in_loop(stmts: &[Statement], local: &RcLocal) -> bool {
    stmts.iter().any(|statement| match statement {
        Statement::While(_) | Statement::Repeat(_) => block_reads_local(std::slice::from_ref(statement), local),
        Statement::NumericFor(node) => block_reads_local(&node.block.lock().0, local),
        Statement::GenericFor(node) => block_reads_local(&node.block.lock().0, local),
        Statement::If(node) => reads_in_loop(&node.then_block.lock().0, local) || reads_in_loop(&node.else_block.lock().0, local),
        _ => false,
    })
}

fn is_identity_producing(rv: &RValue) -> bool {
    match rv {
        RValue::Table(_) | RValue::Closure(_) => true,
        RValue::IfExpression(e) => {
            is_identity_producing(&e.then_value) || is_identity_producing(&e.else_value)
        }
        _ => false,
    }
}

fn target_decl_index(
    s: &Statement,
    decl_map: &FxHashMap<RcLocal, std::ops::Range<usize>>,
    targets: &[Target],
) -> Option<std::ops::Range<usize>> {
    if let Statement::Assign(a) = s {
        if a.prefix
            && a.left.len() == 1
            && a.right.len() == 1
            && let LValue::Local(l) = &a.left[0]
            && let RValue::Closure(c) = &a.right[0]
            && let Some(range) = decl_map.get(l)
            && Arc::as_ptr(&c.function.0) == targets[range.start].func_ptr
        {
            return Some(range.clone());
        }
    }
    None
}

fn deinline_block(
    stmts: &mut Vec<Statement>,
    targets: &[Target],
    decl_map: &FxHashMap<RcLocal, std::ops::Range<usize>>,
    outer_active: &[usize],
    outer_continuation: &[&[Statement]],
    around: &Enclosing<'_>,
    current_func: Option<FnPtr>,
    is_func_tail: bool,
    is_func_body_top: bool,
    loop_tail: bool,
    newly: &mut Progress,
) {
    let body_targets = BodyTargets::of(targets, current_func, newly);
    if !body_targets.any_tried {
        scan_closures(stmts, targets, decl_map, outer_active, newly);
        return;
    }
    let splices_before = newly.splices;
    let mut child_tails = void_return_tails(stmts);
    if is_func_tail && let Some(last) = child_tails.last_mut() {
        *last = true;
    }
    let last_statement = stmts.iter().rposition(|statement| !is_match_trivia(statement));
    {
        let continuations = targets.iter().any(|target| target.cps_loop_return);
        let mut active: Vec<usize> = outer_active.to_vec();
        for j in 0..stmts.len() {
            let (head, rest) = stmts.split_at_mut(j + 1);
            let (before, current) = head.split_at_mut(j);
            let s = &mut current[0];
            let (before, rest): (&[Statement], &[Statement]) = (before, rest);
            let nested = Enclosing::nested(around, before, rest);
            let continuation = if continuations && matches!(s, Statement::If(_)) {
                continuation_segments(rest, outer_continuation)
            } else {
                Vec::new()
            };
            let child_tail = child_tails[j];
            let arm_loop_tail = loop_tail && Some(j) == last_statement;
            match s {
                Statement::If(f) => {
                    for (arm, guard) in [(&f.then_block, Some(&f.condition)), (&f.else_block, None)] {
                        deinline_block(
                            &mut arm.lock().0,
                            targets,
                            decl_map,
                            &active,
                            &continuation,
                            &Enclosing { guard, ..nested },
                            current_func,
                            child_tail,
                            false,
                            arm_loop_tail,
                            newly,
                        );
                    }
                }
                Statement::While(w) => deinline_block(
                    &mut w.block.lock().0,
                    targets,
                    decl_map,
                    &active,
                    &[],
                    &Enclosing { looping: true, ..nested },
                    current_func,
                    false,
                    false,
                    true,
                    newly,
                ),
                Statement::Repeat(r) => deinline_block(
                    &mut r.block.lock().0,
                    targets,
                    decl_map,
                    &active,
                    &[],
                    &Enclosing { looping: true, until: Some(&r.condition), ..nested },
                    current_func,
                    false,
                    false,
                    false,
                    newly,
                ),
                Statement::NumericFor(nf) => deinline_block(
                    &mut nf.block.lock().0,
                    targets,
                    decl_map,
                    &active,
                    &[],
                    &Enclosing { looping: true, vars: std::slice::from_ref(&nf.counter), ..nested },
                    current_func,
                    false,
                    false,
                    true,
                    newly,
                ),
                Statement::GenericFor(gf) => deinline_block(
                    &mut gf.block.lock().0,
                    targets,
                    decl_map,
                    &active,
                    &[],
                    &Enclosing { looping: true, vars: &gf.res_locals, ..nested },
                    current_func,
                    false,
                    false,
                    true,
                    newly,
                ),
                _ => {}
            }
            visit_stmt_rvalues_mut(s, &mut |rv| {
                recurse_into_closures(rv, targets, decl_map, &active, newly);
                true
            });
            if let Some(declared) = target_decl_index(s, decl_map, targets) {
                active.extend(declared);
            }
        }
    }

    let mut active: Vec<usize> = outer_active.to_vec();
    let round = newly.evidence.clone();
    let lines = newly.lines.clone();
    let (mut ordered, mut rivals) = body_targets.prioritize(&active);
    if matches!(round, EvidenceRound::Probe) {
        let binders: FxHashSet<RcLocal> = targets
            .iter()
            .enumerate()
            .filter(|&(i, _)| body_targets.roles[i] == Role::Tried)
            .map(|(_, target)| target.f_local.clone())
            .collect();
        if !binders.is_empty() {
            count_rebuilt_calls(stmts, &binders, current_func, &mut newly.rebuilt);
        }
    }
    let holds_copies = lines.as_ref().is_some_and(|lines| lines.held(current_func).is_some_and(|held| !held.is_empty()));
    let mut i = 0;
    let mut anchor = 0;
    let mut last_occ = Liveness::new(around);
    let mut canon_cache = CanonCache::default();
    let mut filter: Option<LineFilter> = None;
    while i < stmts.len() {
        if ordered.is_empty() {
            if let Some(declared) = target_decl_index(&stmts[i], decl_map, targets) {
                active.extend(declared);
                (ordered, rivals) = body_targets.prioritize(&active);
            }
            i += 1;
            continue;
        }
        if anchor < i {
            anchor = i;
        }
        while anchor < stmts.len() && matches!(stmts[anchor], Statement::Empty(_)) {
            anchor += 1;
        }
        let mut found = try_match_at(
            stmts,
            i,
            anchor,
            targets,
            &ordered,
            &rivals,
            Some(filter.get_or_insert_with(|| LineFilter::new(stmts, targets, &body_targets))),
            newly,
            splices_before,
            current_func,
            is_func_tail,
            is_func_body_top,
            outer_continuation,
            loop_tail,
            &mut last_occ,
            &mut canon_cache,
        )
        .map(|hit| (hit, None));
        if let Some((hit, _)) = &found
            && let Some(inferred) = &hit.inferred
            && let Some(guard) = around.guard
            && stmts[..i].iter().all(is_match_trivia)
            && stmts[i + hit.consume..].iter().all(is_match_trivia)
            && targets.iter().filter(|t| t.f_local == hit.f_local).any(|t| tests_like(t, &t.pat, guard, inferred))
        {
            found = None;
        }
        if found.is_none()
            && holds_copies
            && let Some(at) = interleaved_declaration(stmts, i)
        {
            let mut to = i;
            while to > 0 && i - to < 3 && is_initialized_declaration(&stmts[to - 1]) {
                to -= 1;
            }
            let declaration = stmts.remove(at);
            stmts.insert(to, declaration);
            canon_cache.spliced(stmts, to, at + 1 - to, at + 1 - to);
            last_occ.spliced(stmts, to, at + 1 - to, at + 1 - to);
            let next = (i + 1..stmts.len()).find(|&k| !matches!(stmts[k], Statement::Empty(_))).unwrap_or(stmts.len());
            let retried = try_match_at(
                stmts,
                i + 1,
                next,
                targets,
                &ordered,
                &rivals,
                None,
                newly,
                splices_before,
                current_func,
                is_func_tail,
                false,
                outer_continuation,
                loop_tail,
                &mut last_occ,
                &mut canon_cache,
            );
            let whole_body = |hit: &Hit| is_func_body_top && i == 0 && i + 1 + hit.consume >= stmts.len()
                && !lines.as_ref().is_some_and(|lines| lines.copies(current_func, hit.proto) > 0);
            match retried.filter(|hit| !whole_body(hit)) {
                Some(hit) if !(hit.evidence && matches!(round, EvidenceRound::Probe)) => {
                    let below = i - hit.absorbed.min(i - to);
                    if below > to {
                        let declaration = stmts.remove(to);
                        stmts.insert(below, declaration);
                        canon_cache.spliced(stmts, to, below + 1 - to, below + 1 - to);
                        last_occ.spliced(stmts, to, below + 1 - to, below + 1 - to);
                    }
                    i += 1;
                    anchor = next;
                    found = Some((hit, None));
                }
                other => {
                    let declaration = stmts.remove(to);
                    stmts.insert(at, declaration);
                    canon_cache.spliced(stmts, to, at + 1 - to, at + 1 - to);
                    last_occ.spliced(stmts, to, at + 1 - to, at + 1 - to);
                    if let Some(hit) = other {
                        newly.probe(current_func, &hit);
                        i += hit.consume + 1;
                        continue;
                    }
                }
            }
        }
        let table = |statement: &Statement| inert_declaration(statement)
            && matches!(statement, Statement::Assign(declaration) if matches!(declaration.right.as_slice(), [RValue::Table(_)]));
        let most = (1..=3usize.min(i.saturating_sub(1))).take_while(|&k| table(&stmts[i - k])).last().unwrap_or(0);
        let mut probed_past = None;
        for inert in 1..=most {
            let read_temp = match &stmts[i - inert - 1] {
                Statement::Assign(temp) if is_initialized_declaration(&stmts[i - inert - 1]) => {
                    temp.left[0].as_local().is_some_and(|temp| block_reads_local(std::slice::from_ref(&stmts[i]), temp))
                }
                _ => false,
            };
            if found.is_some() || !holds_copies || !read_temp {
                continue;
            }
            let at = i - inert;
            let mut to = at;
            while to > 0 && at - to < 3 && is_initialized_declaration(&stmts[to - 1]) {
                to -= 1;
            }
            let moved: Vec<Statement> = stmts.drain(at..i).collect();
            stmts.splice(to..to, moved);
            canon_cache.spliced(stmts, to, i - to, i - to);
            last_occ.spliced(stmts, to, i - to, i - to);
            let retried = try_match_at(
                stmts,
                i,
                anchor,
                targets,
                &ordered,
                &rivals,
                None,
                newly,
                splices_before,
                current_func,
                is_func_tail,
                is_func_body_top,
                outer_continuation,
                loop_tail,
                &mut last_occ,
                &mut canon_cache,
            );
            let temps = at - to;
            match retried {
                Some(hit) if hit.absorbed > 0 && !(hit.evidence && matches!(round, EvidenceRound::Probe)) => {
                    let below = to + temps - hit.absorbed.min(temps);
                    if below > to {
                        let moved: Vec<Statement> = stmts.drain(to..to + inert).collect();
                        stmts.splice(below..below, moved);
                        canon_cache.spliced(stmts, to, i - to, i - to);
                        last_occ.spliced(stmts, to, i - to, i - to);
                    }
                    found = Some((hit, None));
                }
                other => {
                    let moved: Vec<Statement> = stmts.drain(to..to + inert).collect();
                    stmts.splice(at..at, moved);
                    canon_cache.spliced(stmts, to, i - to, i - to);
                    last_occ.spliced(stmts, to, i - to, i - to);
                    if let Some(hit) = other.filter(|hit| hit.absorbed > 0) {
                        newly.probe(current_func, &hit);
                        probed_past = Some(hit.consume);
                        break;
                    }
                }
            }
        }
        if let Some(consume) = probed_past {
            i += consume;
            continue;
        }
        if found.is_none() && holds_copies {
            for (end, at) in distant_literal_results(stmts, i, &ordered, targets) {
                let declaration = stmts.remove(at);
                stmts.insert(end, declaration);
                canon_cache.spliced(stmts, end, at + 1 - end, at + 1 - end);
                last_occ.spliced(stmts, end, at + 1 - end, at + 1 - end);
                let retried = try_match_at(
                    stmts,
                    i,
                    anchor,
                    targets,
                    &ordered,
                    &rivals,
                    None,
                    newly,
                    splices_before,
                    current_func,
                    is_func_tail,
                    is_func_body_top,
                    outer_continuation,
                    loop_tail,
                    &mut last_occ,
                    &mut canon_cache,
                );
                if let Some(hit) = retried
                    && !(hit.evidence && matches!(round, EvidenceRound::Probe))
                {
                    found = Some((hit, None));
                    break;
                }
                let declaration = stmts.remove(end);
                stmts.insert(at, declaration);
                canon_cache.spliced(stmts, end, at + 1 - end, at + 1 - end);
                last_occ.spliced(stmts, end, at + 1 - end, at + 1 - end);
            }
        }
        if found.is_none() {
            for (outer, inner) in joined_guard_splits(&stmts[i]) {
                let window = [inner];
                let (mut liveness, mut cache) = (Liveness::default(), CanonCache::default());
                if let Some(hit) = try_match_at(
                    &window,
                    0,
                    0,
                    targets,
                    &ordered,
                    &rivals,
                    None,
                    newly,
                    splices_before,
                    current_func,
                    false,
                    false,
                    &[],
                    false,
                    &mut liveness,
                    &mut cache,
                ) && hit.consume == 1
                    && hit.absorbed == 0
                    && hit.results.is_empty()
                    && hit.host.is_none()
                    && hit.tail_ret.is_none()
                    && !hit.returns_value
                {
                    found = Some((hit, Some(outer)));
                    break;
                }
            }
        }
        let mut joined_tail: Option<Return> = None;
        if found.is_none()
            && holds_copies
            && let Some((window, tail)) = guarded_tail(stmts, i)
        {
            let (mut liveness, mut cache) = (Liveness::default(), CanonCache::default());
            if let Some(hit) = try_match_at(
                &window,
                0,
                0,
                targets,
                &ordered,
                &rivals,
                None,
                newly,
                splices_before,
                current_func,
                false,
                false,
                &[],
                false,
                &mut liveness,
                &mut cache,
            ) && hit.consume == window.len()
                && hit.absorbed == 0
                && hit.results.is_empty()
                && hit.host.is_none()
                && hit.tail_ret.is_none()
                && !hit.returns_value
            {
                found = Some((hit, None));
                joined_tail = Some(tail);
            }
        }
        if let Some((hit, guard)) = found {
            if hit.evidence && matches!(round, EvidenceRound::Probe) {
                newly.probe(current_func, &hit);
                i += if hit.mode == "site_embedded" { hit.consume - 1 } else { hit.consume }.max(1);
                continue;
            }
            filter = None;
            let again = hit.evidence && hit.host.is_some() && matches!(round, EvidenceRound::Admit(_));
            let mut args = hit.args;
            fill_left_out(&mut args, hit.read_arity);
            let mut call = Call::new(RValue::Local(hit.f_local.clone()), args)
                .reconstructed(crate::call_origins::Kind::StatementDeinline);
            call.one_result = hit.single_valued;
            let stmt = match hit.host {
                Some(mut host) => {
                    if let Some((placeholder, wrap)) = &hit.placeholder {
                        let value = if *wrap { RValue::Select(Select::Call(call)) } else { RValue::Call(call) };
                        fill_placeholder(&mut host, placeholder, value);
                    }
                    select_prefix_calls(&mut host);
                    host
                }
                None if hit.returns_value => {
                    let mut values = hit.returned_before;
                    values.push(RValue::Call(call));
                    Statement::Return(Return::new(values))
                }
                None if hit.results.is_empty() => Statement::Call(call),
                None => Statement::Assign(Assign {
                    node_origin: Default::default(),
                    left: hit.results.into_iter().map(LValue::Local).collect(),
                    right: vec![RValue::Call(call)],
                    prefix: !hit.assign,
                    parallel: false,
                    compound: false,
                }),
            };
            let mut replacement = vec![stmt];
            if let Some(ret) = hit.tail_ret {
                replacement.push(Statement::Return(Return::new(vec![ret])));
            }
            if let Some(guard) = guard {
                replacement = vec![If::new(guard, Block(replacement), Block::default()).into()];
            }
            let advance = replacement.len();
            let start = i - hit.absorbed;
            let mut removed = i + hit.consume - start;
            if let Some(tail) = joined_tail {
                replacement.push(Statement::Return(tail));
                removed = stmts.len() - start;
            }
            if current_func.is_some() {
                let (mut gone, mut new) = (Vec::new(), Vec::new());
                for statement in &stmts[start..start + removed] {
                    crate::literal_sharing::statement_locals(statement, &mut gone);
                }
                for statement in &replacement {
                    crate::literal_sharing::statement_locals(statement, &mut new);
                }
                let mut declared = FxHashSet::default();
                crate::literal_sharing::declared_locals(&replacement, &mut declared);
                if !crate::literal_sharing::admit(current_func, &gone, &new, &declared) {
                    newly.reordered = true;
                    if let Some(declared) = target_decl_index(&stmts[i], decl_map, targets) {
                        active.extend(declared);
                    }
                    i += 1;
                    continue;
                }
            }
            newly.moved_functions = newly.moved_functions || block_has_closure(&stmts[start..start + removed]);
            let added = replacement.len();
            stmts.splice(start..start + removed, replacement);
            if !hit.mode.is_empty() {
                crate::telemetry::count(hit.mode, 1);
            }
            newly.binders.insert(hit.f_local);
            newly.splices += 1;
            newly.bodies.insert(current_func);
            i = if again { start } else { start + advance };
            canon_cache.spliced(stmts, start, removed, added);
            last_occ.spliced(stmts, start, removed, added);
            anchor = i;
        } else {
            if let Some(declared) = target_decl_index(&stmts[i], decl_map, targets) {
                active.extend(declared);
                (ordered, rivals) = body_targets.prioritize(&active);
            }
            i += 1;
        }
    }
}

#[cfg(test)]
pub(crate) fn stmt_rvalues_mut(s: &mut Statement) -> Vec<&mut RValue> {
    match s {
        Statement::Assign(a) => {
            let mut v: Vec<&mut RValue> = a.right.iter_mut().collect();
            for l in &mut a.left {
                if let LValue::Index(i) = l {
                    v.push(i.left.as_mut());
                    v.push(i.right.as_mut());
                }
            }
            v
        }
        Statement::Call(c) => {
            let mut v: Vec<&mut RValue> = vec![c.value.as_mut()];
            v.extend(c.arguments.iter_mut());
            v
        }
        Statement::MethodCall(m) => {
            let mut v: Vec<&mut RValue> = vec![m.value.as_mut()];
            v.extend(m.arguments.iter_mut());
            v
        }
        Statement::Return(r) => r.values.iter_mut().collect(),
        Statement::If(f) => vec![&mut f.condition],
        Statement::While(w) => vec![&mut w.condition],
        Statement::Repeat(r) => vec![&mut r.condition],
        Statement::NumericFor(nf) => vec![&mut nf.initial, &mut nf.limit, &mut nf.step],
        Statement::GenericFor(gf) => gf.right.iter_mut().collect(),
        Statement::SetList(sl) => {
            let mut v: Vec<&mut RValue> = sl.values.iter_mut().collect();
            if let Some(t) = &mut sl.tail {
                v.push(t);
            }
            v
        }
        _ => Vec::new(),
    }
}

pub(crate) fn stmt_rvalues(s: &Statement) -> Vec<&RValue> {
    match s {
        Statement::Assign(a) => {
            let mut v: Vec<&RValue> = a.right.iter().collect();
            for l in &a.left {
                if let LValue::Index(i) = l {
                    v.push(i.left.as_ref());
                    v.push(i.right.as_ref());
                }
            }
            v
        }
        Statement::Call(c) => {
            let mut v: Vec<&RValue> = vec![c.value.as_ref()];
            v.extend(c.arguments.iter());
            v
        }
        Statement::MethodCall(m) => {
            let mut v: Vec<&RValue> = vec![m.value.as_ref()];
            v.extend(m.arguments.iter());
            v
        }
        Statement::Return(r) => r.values.iter().collect(),
        Statement::If(f) => vec![&f.condition],
        Statement::While(w) => vec![&w.condition],
        Statement::Repeat(r) => vec![&r.condition],
        Statement::NumericFor(nf) => vec![&nf.initial, &nf.limit, &nf.step],
        Statement::GenericFor(gf) => gf.right.iter().collect(),
        Statement::SetList(sl) => {
            let mut v: Vec<&RValue> = sl.values.iter().collect();
            if let Some(t) = &sl.tail {
                v.push(t);
            }
            v
        }
        _ => Vec::new(),
    }
}

fn scan_closures(
    stmts: &mut [Statement],
    targets: &[Target],
    decl_map: &FxHashMap<RcLocal, std::ops::Range<usize>>,
    outer_active: &[usize],
    newly: &mut Progress,
) {
    let mut active = std::borrow::Cow::Borrowed(outer_active);
    for s in stmts {
        let blocks = match s {
            Statement::If(f) => [Some(&f.then_block), Some(&f.else_block)],
            Statement::While(w) => [Some(&w.block), None],
            Statement::Repeat(r) => [Some(&r.block), None],
            Statement::NumericFor(nf) => [Some(&nf.block), None],
            Statement::GenericFor(gf) => [Some(&gf.block), None],
            _ => [None, None],
        };
        for block in blocks.into_iter().flatten() {
            scan_closures(&mut block.lock().0, targets, decl_map, &active, newly);
        }
        visit_stmt_rvalues_mut(s, &mut |rv| {
            recurse_into_closures(rv, targets, decl_map, &active, newly);
            true
        });
        if let Some(declared) = target_decl_index(s, decl_map, targets) {
            active.to_mut().extend(declared);
        }
    }
}

fn recurse_into_closures(
    rv: &mut RValue,
    targets: &[Target],
    decl_map: &FxHashMap<RcLocal, std::ops::Range<usize>>,
    active: &[usize],
    newly: &mut Progress,
) {
    match rv {
        RValue::Closure(c) => {
            if newly.loud.as_ref().is_some_and(|loud| !loud.holds(&c.function)) {
                return;
            }
            let fp = Arc::as_ptr(&c.function.0);
            let active = function_scope(active, targets, fp, newly);
            let active = active.as_ref();
            let mut function = c.function.0.lock();
            let function = &mut *function;
            if let Some(lines) = &newly.lines {
                lines.protos.borrow_mut().insert(fp, function.bytecode_proto_id);
            }
            let pattern = targets.iter().any(|t| t.func_ptr == fp) || set_aside_body(fp, function, targets, newly);
            deinline_block(
                &mut function.body.0,
                targets,
                decl_map,
                active,
                &[],
                &Enclosing::function(&function.parameters),
                Some(fp),
                true,
                pattern,
                false,
                newly,
            );
            scan_orphan_bodies(&function.orphans, targets, decl_map, active, newly);
        }
        RValue::Call(c) => {
            recurse_into_closures(c.value.as_mut(), targets, decl_map, active, newly);
            for a in &mut c.arguments {
                recurse_into_closures(a, targets, decl_map, active, newly);
            }
        }
        RValue::MethodCall(m) => {
            recurse_into_closures(m.value.as_mut(), targets, decl_map, active, newly);
            for a in &mut m.arguments {
                recurse_into_closures(a, targets, decl_map, active, newly);
            }
        }
        RValue::Index(i) => {
            recurse_into_closures(i.left.as_mut(), targets, decl_map, active, newly);
            recurse_into_closures(i.right.as_mut(), targets, decl_map, active, newly);
        }
        RValue::Unary(u) => {
            recurse_into_closures(u.value.as_mut(), targets, decl_map, active, newly)
        }
        RValue::Binary(b) => {
            recurse_into_closures(b.left.as_mut(), targets, decl_map, active, newly);
            recurse_into_closures(b.right.as_mut(), targets, decl_map, active, newly);
        }
        RValue::Table(t) => {
            for (k, v) in &mut t.0 {
                if let Some(k) = k {
                    recurse_into_closures(k, targets, decl_map, active, newly);
                }
                recurse_into_closures(v, targets, decl_map, active, newly);
            }
        }
        RValue::Select(Select::Call(c)) => {
            recurse_into_closures(c.value.as_mut(), targets, decl_map, active, newly);
            for a in &mut c.arguments {
                recurse_into_closures(a, targets, decl_map, active, newly);
            }
        }
        RValue::Select(Select::MethodCall(m)) => {
            recurse_into_closures(m.value.as_mut(), targets, decl_map, active, newly);
            for a in &mut m.arguments {
                recurse_into_closures(a, targets, decl_map, active, newly);
            }
        }
        RValue::IfExpression(e) => {
            recurse_into_closures(e.condition.as_mut(), targets, decl_map, active, newly);
            recurse_into_closures(e.then_value.as_mut(), targets, decl_map, active, newly);
            recurse_into_closures(e.else_value.as_mut(), targets, decl_map, active, newly);
        }
        _ => {}
    }
}

struct Site {
    width: usize,
    unified: Unified,
    tail_ret: Option<RValue>,
}

fn record_site(
    site: &mut Option<Site>,
    ambiguous: &mut bool,
    w: usize,
    u: &Unified,
    tail_ret: Option<&RValue>,
) {
    let found = || Some(Site { width: w, unified: u.clone(), tail_ret: tail_ret.cloned() });
    match site {
        None => *site = found(),
        Some(prev) if prev.unified.inferred.is_some() && u.inferred.is_none() => {
            *site = found();
            *ambiguous = false;
        }
        Some(prev) if prev.unified.inferred.is_none() && u.inferred.is_some() => {}
        Some(prev) => {
            let same_ret = match (prev.tail_ret.as_ref(), tail_ret) {
                (None, None) => true,
                (Some(a), Some(b)) => rvalue_exact_eq(a, b),
                _ => false,
            };
            if !args_vec_eq(&prev.unified.args, &u.args) || !same_ret || prev.unified.returned != u.returned {
                *ambiguous = true;
            }
        }
    }
}

fn value_tail_ret(stmts: &[Statement], i: usize, w: usize, is_func_tail: bool) -> Option<RValue> {
    if !is_func_tail || i + w != stmts.len().checked_sub(1)? {
        return None;
    }
    let ret = match &stmts[i + w] {
        Statement::Return(r) if r.values.len() == 1 => r.values[0].clone(),
        _ => return None,
    };
    if matches!(
        ret,
        RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_) | RValue::Select(_)
    ) || ret.has_side_effects()
    {
        return None;
    }
    let raw = &stmts[i..i + w];
    if !block_has_return(raw) {
        return None;
    }
    tail_ret_for_window(raw, ret)
}

fn arm_tail_ret(stmts: &[Statement], i: usize, w: usize, is_func_tail: bool) -> Option<RValue> {
    if !is_func_tail || i + w != stmts.len() {
        return None;
    }
    let raw = &stmts[i..i + w];
    if !matches!(
        raw.iter().rev().find(|s| !is_match_trivia(s)),
        Some(Statement::If(_))
    ) || !block_always_returns(raw)
    {
        return None;
    }
    let ret = first_return_value(raw)?;
    if matches!(
        ret,
        RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_) | RValue::Select(_)
    ) || ret.has_side_effects()
    {
        return None;
    }
    tail_ret_for_window(raw, ret)
}

fn tail_ret_for_window(raw: &[Statement], ret: RValue) -> Option<RValue> {
    if !all_returns_are(raw, &ret) {
        return None;
    }
    let mut written: FxHashSet<RcLocal> = FxHashSet::default();
    collect_written(raw, &mut written);
    for r in ret.values_read() {
        if written.contains(r) {
            return None;
        }
    }
    Some(ret)
}

fn first_return_value(stmts: &[Statement]) -> Option<RValue> {
    for s in stmts {
        match s {
            Statement::Return(r) if r.values.len() == 1 => return Some(r.values[0].clone()),
            Statement::Return(_) => return None,
            Statement::If(f) => {
                if let Some(v) = first_return_value(&f.then_block.lock().0) {
                    return Some(v);
                }
                if let Some(v) = first_return_value(&f.else_block.lock().0) {
                    return Some(v);
                }
            }
            Statement::While(w) => {
                if let Some(v) = first_return_value(&w.block.lock().0) {
                    return Some(v);
                }
            }
            Statement::Repeat(r) => {
                if let Some(v) = first_return_value(&r.block.lock().0) {
                    return Some(v);
                }
            }
            Statement::NumericFor(nf) => {
                if let Some(v) = first_return_value(&nf.block.lock().0) {
                    return Some(v);
                }
            }
            Statement::GenericFor(gf) => {
                if let Some(v) = first_return_value(&gf.block.lock().0) {
                    return Some(v);
                }
            }
            _ => {}
        }
    }
    None
}

fn block_always_returns(stmts: &[Statement]) -> bool {
    match stmts.iter().rev().find(|s| !is_match_trivia(s)) {
        Some(Statement::Return(_)) => true,
        Some(Statement::If(f)) => {
            block_always_returns(&f.then_block.lock().0)
                && block_always_returns(&f.else_block.lock().0)
        }
        _ => false,
    }
}

fn all_returns_are(stmts: &[Statement], ret: &RValue) -> bool {
    stmts.iter().all(|s| match s {
        Statement::Return(r) => r.values.len() == 1 && rvalue_exact_eq(&r.values[0], ret),
        Statement::If(f) => {
            all_returns_are(&f.then_block.lock().0, ret)
                && all_returns_are(&f.else_block.lock().0, ret)
        }
        Statement::While(w) => all_returns_are(&w.block.lock().0, ret),
        Statement::Repeat(r) => all_returns_are(&r.block.lock().0, ret),
        Statement::NumericFor(nf) => all_returns_are(&nf.block.lock().0, ret),
        Statement::GenericFor(gf) => all_returns_are(&gf.block.lock().0, ret),
        _ => true,
    })
}

fn rewrite_return_to_void(stmts: &[Statement], ret: &RValue) -> Vec<Statement> {
    stmts
        .iter()
        .map(|s| match s {
            Statement::Return(r) if r.values.len() == 1 && rvalue_exact_eq(&r.values[0], ret) => {
                Statement::Return(Return::default())
            }
            Statement::If(f) => Statement::If(If::new(
                f.condition.clone(),
                Block(rewrite_return_to_void(&f.then_block.lock().0, ret)),
                Block(rewrite_return_to_void(&f.else_block.lock().0, ret)),
            )),
            Statement::While(w) => Statement::While(While::new(
                w.condition.clone(),
                Block(rewrite_return_to_void(&w.block.lock().0, ret)),
            )),
            Statement::Repeat(r) => Statement::Repeat(Repeat::new(
                r.condition.clone(),
                Block(rewrite_return_to_void(&r.block.lock().0, ret)),
            )),
            Statement::NumericFor(nf) => Statement::NumericFor(Box::new(NumericFor {
                initial: nf.initial.clone(),
                limit: nf.limit.clone(),
                step: nf.step.clone(),
                counter: nf.counter.clone(),
                block: Arc::new(Mutex::new(Block(rewrite_return_to_void(
                    &nf.block.lock().0,
                    ret,
                )))),
            })),
            Statement::GenericFor(gf) => Statement::GenericFor(GenericFor {
                res_locals: gf.res_locals.clone(),
                right: gf.right.clone(),
                block: Arc::new(Mutex::new(Block(rewrite_return_to_void(
                    &gf.block.lock().0,
                    ret,
                )))),
                origin: gf.origin,
            }),
            other => other.clone(),
        })
        .collect()
}

struct Hit {
    f_local: RcLocal,
    consume: usize,
    args: Vec<RValue>,
    results: Vec<RcLocal>,
    tail_ret: Option<RValue>,
    host: Option<Statement>,
    inferred: Option<RcLocal>,
    assign: bool,
    absorbed: usize,
    written: Vec<usize>,
    first_moved: Option<usize>,
    discarded: bool,
    returns_value: bool,
    returned_before: Vec<RValue>,
    placeholder: Option<(RcLocal, bool)>,
    mode: &'static str,
    single_valued: bool,
    partial: Option<usize>,
    evidence: bool,
    proto: Option<usize>,
    shaped: usize,
    read_arity: usize,
    by_lines: bool,
    place: usize,
    host_inert: bool,
}

impl Hit {
    fn call(t: &Target, consume: usize, u: Unified, results: Vec<RcLocal>) -> Hit {
        Hit {
            f_local: t.f_local.clone(),
            consume,
            args: u.args,
            results,
            tail_ret: None,
            host: None,
            inferred: u.inferred,
            assign: false,
            absorbed: 0,
            written: u.written,
            first_moved: u.first_moved,
            discarded: false,
            returns_value: false,
            returned_before: Vec::new(),
            placeholder: None,
            mode: "",
            single_valued: t.single_valued,
            place: 0,
            by_lines: false,
            host_inert: false,
            partial: None,
            evidence: t.evidence,
            proto: t.proto,
            shaped: 1,
            read_arity: t.read_arity(),
        }
    }

    fn covered(&self) -> usize {
        self.absorbed + self.consume
    }

    fn extent(&self) -> (usize, usize) {
        (self.covered(), self.partial.unwrap_or(usize::MAX))
    }
}

fn try_match_at(
    stmts: &[Statement],
    i: usize,
    anchor: usize,
    targets: &[Target],
    ordered: &[usize],
    rivals: &[usize],
    filter: Option<&LineFilter>,
    progress: &mut Progress,
    splices_before: usize,
    current_func: Option<FnPtr>,
    is_func_tail: bool,
    is_func_body_top: bool,
    outer_continuation: &[&[Statement]],
    loop_tail: bool,
    last_occ: &mut Liveness,
    canon_cache: &mut CanonCache,
) -> Option<Hit> {
    if ordered.is_empty() {
        return None;
    }
    canon_cache.clear();
    dprof::inc(&dprof::MATCH_CALLS, 1);
    crate::telemetry::count("match_calls", 1);
    let _mt = dprof::T::new(&dprof::MATCH_US);
    let anchor_stmt = stmts.get(anchor);
    let anchor_disc = anchor_stmt.map(std::mem::discriminant);
    let anchor_key = anchor_stmt.and_then(stmt_anchor_key);
    let anchor_is_if = matches!(anchor_stmt, Some(Statement::If(_)));
    let block = stmts.as_ptr() as usize;
    let found_at = &mut progress.found;
    let rescan = progress.rescan.as_ref().filter(|_| progress.splices == splices_before);
    let tried_everywhere = rescan.is_some_and(|rescan| rescan.everywhere.contains(&current_func));
    let assign_kind = std::mem::discriminant(&Statement::Assign(Assign::new(Vec::new(), Vec::new())));
    let mut attempt = |ti: usize| -> Result<Option<Hit>, ()> {
        let t = &targets[ti];
        if current_func == Some(t.func_ptr) {
            return Ok(None);
        }
        if t.pat.is_empty() || (i == anchor && filter.is_some_and(|filter| filter.rules_out(i, ti, t.own_lines))) {
            return Ok(None);
        }
        let head_may_vanish = t.specializable
            && (matches!(t.pat[0], Statement::If(_)) || leading_scalar_snapshot(&t.pat).is_some());
        let use_disc = !head_may_vanish
            && (t.kind == TKind::Void || (t.kind == TKind::Value && t.value_anchor == ValueAnchor::AtPrefix));
        let fused_head = anchor_is_if && t.pat0_kind == assign_kind;
        let filtered = use_disc
            && ((anchor_disc != Some(t.pat0_kind) && !fused_head)
                || matches!((anchor_key, t.pat0_anchor_key), (Some(ak), Some(tk)) if ak != tk));
        let hosted_only = filtered && specialized_host(t).is_some();
        if filtered && !hosted_only {
            return Ok(None);
        }
        if !t.search.spend(t.pat_spine_len.saturating_add(2)) { return Err(()); }
        let seen_without_site = rescan.is_some_and(|rescan| {
            (rescan.tried[ti] || (tried_everywhere && !t.late()))
                && !rescan.with_closure[ti]
                && !rescan.found.contains(&(block, i, ti))
        });
        if t.late() && !t.assigns {
            return Ok(None);
        }
        if t.lines.as_ref().is_some_and(|lines| lines.absent(current_func, t.proto)) {
            return Ok(None);
        }
        let is_func_body_top = is_func_body_top && !t.lines.as_ref().is_some_and(|lines| lines.copies(current_func, t.proto) > 0);
        let reach = filter.filter(|_| i == anchor).map_or(stmts.len(), |filter| filter.reach(i, t.own_lines));
        let mut hit = if seen_without_site {
            None
        } else if t.hosted_only || hosted_only {
            match_hosted_value(stmts, i, anchor, t, canon_cache, current_func)
        } else { match (t.kind, t.value_anchor) {
            (TKind::Void, _) => match_void(
                stmts,
                i,
                t,
                is_func_tail,
                is_func_body_top,
                outer_continuation,
                loop_tail,
                last_occ,
                canon_cache,
                current_func,
            ),
            (TKind::Value, _) if t.loop_exit_at.is_some() => {
                match_value_loop(stmts, i, t, is_func_body_top, last_occ, current_func)
                    .or_else(|| match_own_local_loop(stmts, i, t, is_func_body_top, last_occ, current_func))
            }
            (TKind::Value, ValueAnchor::AtResultDecl) => {
                match_value(stmts, i, t, is_func_body_top, last_occ, canon_cache, current_func)
                    .or_else(|| match_returned_value(stmts, i, t, is_func_body_top, last_occ, canon_cache, current_func))
            }
            (TKind::Value, ValueAnchor::AtPrefix) => {
                match_value_prefixed(stmts, i, t, current_func, is_func_body_top, last_occ, reach)
                    .or_else(|| match_returned_value(stmts, i, t, is_func_body_top, last_occ, canon_cache, current_func))
                    .or_else(|| {
                        (!narrow_prefix(&t.pat) || may_specialize(t))
                            .then(|| match_value(stmts, i, t, is_func_body_top, last_occ, canon_cache, current_func))
                            .flatten()
                    })
            }
        } };
        if hit.is_some() {
            found_at.insert((block, i, ti));
        }
        if hit.is_none() && t.assigns && t.kind == TKind::Value && !t.hosted_only && assign_head_may_match(t, anchor_stmt, anchor_key) {
            hit = match_assigned_value(stmts, i, t, is_func_body_top, last_occ, canon_cache, current_func);
        }
        if hit.is_none() && !seen_without_site && !t.hosted_only && !hosted_only && t.kind == TKind::Value && t.loop_exit_at.is_none() {
            hit = match_hosted_value(stmts, i, anchor, t, canon_cache, current_func);
            if hit.is_some() {
                found_at.insert((block, i, ti));
            }
        }
        let hit = hit.filter(|hit| !hit.inferred.as_ref().is_some_and(|param| continues_pruned_branch(t, param, stmts, i + hit.consume)));
        let hit = hit.filter(|hit| {
            let covered = if hit.host.is_some() { anchor..anchor + 1 } else { i..i + hit.consume };
            !written_elsewhere(stmts.get(covered).unwrap_or_default(), t.own_lines)
        });
        let hit = hit.map(|hit| host_returned_cell(stmts, i, hit, t, current_func).unwrap_or_else(|hit| hit));
        let hit = hit.map(|mut hit| {
            if t.evidence && hit.host.is_none() {
                hit.by_lines = on_helper_lines(stmts.get(i..i + hit.consume).unwrap_or_default(), t.own_lines);
            }
            hit.by_lines &= !block_has_closure(&t.pat);
            hit
        });
        let hit = hit.filter(|hit| {
            !t.evidence
                || wrapped_callee(&t.pat).is_none_or(|callee| !holds_rebuilt_call(&stmts[i..(i + hit.consume).min(stmts.len())], callee))
        });
        let hit = hit.map(|mut hit| {
            if t.evidence && hit.host.is_some() && let (Some(pattern), Some(statement)) = (&t.hosted, stmts.get(anchor)) {
                let shaped = std::cell::Cell::new(0);
                holds_shape(statement, &|value| {
                    if value_kind(value) == value_kind(pattern) && {
                        let mut bindings = Bindings::default();
                        unify_returned_value(&t.ctx(), pattern, value, &mut bindings).is_ok()
                            && resolve_equations(t, &mut bindings, current_func).is_ok()
                    } {
                        shaped.set(shaped.get() + 1);
                    }
                    false
                });
                hit.shaped = shaped.get().max(1);
            }
            hit
        });
        Ok(hit.and_then(|hit| absorb_arguments(stmts, i, t, Hit { discarded: t.discarded, ..hit }, last_occ, is_func_body_top)))
    };
    fn offer(found: &mut Option<Hit>, tied: &mut Vec<RcLocal>, hit: Hit) {
        match found {
            Some(best) if best.covered() == hit.covered() && best.f_local == hit.f_local => {
                if (best.discarded && !hit.discarded) || (best.discarded == hit.discarded && hit.extent() > best.extent()) {
                    *found = Some(hit);
                }
            }
            Some(best) if best.extent() > hit.extent() => {}
            Some(best) if best.extent() == hit.extent() && best.place != 0 && hit.place != 0 && best.place != hit.place => {}
            Some(best) if best.extent() == hit.extent() => tied.push(hit.f_local),
            _ => {
                tied.clear();
                *found = Some(hit);
            }
        }
    }
    let mut found: Option<Hit> = None;
    let mut tied: Vec<RcLocal> = Vec::new();
    for &ti in ordered {
        let Ok(hit) = attempt(ti) else { return None };
        if let Some(h) = hit {
            offer(&mut found, &mut tied, h);
        }
    }
    if found.is_some() {
        for &ti in rivals {
            match attempt(ti) {
                Ok(None) => {}
                Ok(Some(rival)) => offer(&mut found, &mut tied, rival),
                Err(()) => return None,
            }
        }
    }
    if !tied.is_empty() {
        progress.contested.extend(tied);
        progress.contested.extend(found.map(|best| best.f_local));
        return refused("ambiguous");
    }
    if ordered.iter().chain(rivals).next().is_some_and(|&ti| targets[ti].search.exhausted()) {
        return None;
    }
    found
}

fn match_void(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_tail: bool,
    is_func_body_top: bool,
    outer_continuation: &[&[Statement]],
    loop_tail: bool,
    last_occ: &mut Liveness,
    canon_cache: &mut CanonCache,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let kc = t.pat.len();
    let start = i;
    if head_refused(t, &stmts[start..]) {
        return None;
    }
    let spread = if t.specializable { statements_spread(&t.pat) } else { 0 };
    let max_w = raw_width_for_effective(stmts, start, (t.pat_spine_len + 1).max(spread));
    let mut site: Option<Site> = None;
    let mut ambiguous = false;
    let min_w = if t.specializable { 1 } else { kc };
    let mut grown = WindowGrowth::new(stmts, start, min_w);
    for w in min_w..=max_w {
        dprof::inc(&dprof::WIDTH_ITERS, 1);
        crate::telemetry::count("width_candidates", 1);
        let raw = &stmts[start..start + w];
        let (top_len, has_return) = grown.extend_to(stmts, start + w);
        if is_func_body_top && i == 0 && start + w == stmts.len() {
            continue;
        }
        if w < kc || top_len < kc {
            let shorter = may_specialize(t)
                && top_len < kc
                && top_len >= t.specialized_floor
                && !(has_return && !(is_func_tail && start + w == stmts.len()));
            if shorter {
                let plain = canon_window(canon_cache, t, stmts, start, w);
                if charge_unify(t, &plain)
                    && let Some(u) = try_unify_specialized_site(t, &plain, current_func)
                    && !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals)
                {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                }
            }
            continue;
        }
        if top_len > kc && top_len <= spread && !has_return {
            let plain = canon_window(canon_cache, t, stmts, start, w);
            if charge_unify(t, &plain)
                && let Some(u) = try_unify_specialized_site(t, &plain, current_func)
                && u.inferred.is_none()
                && !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals)
            {
                record_site(&mut site, &mut ambiguous, w, &u, None);
            }
        }
        // Attempt 1 — plain canon, with tail-safety for consuming a caller return.
        if top_len == kc {
            let plain_blocked = has_return && !(is_func_tail && start + w == stmts.len());
            if !plain_blocked && plain_kinds_may_match(t, raw) {
                let plain = canon_window(canon_cache, t, stmts, start, w);
                if let Some(u) = try_unify_site_any(t, &plain, current_func) {
                    if !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals) {
                        record_site(&mut site, &mut ambiguous, w, &u, None);
                    }
                }
            }
            if t.cps_loop_return && (start + w < stmts.len() || !outer_continuation.is_empty()) {
                let plain = canon_window(canon_cache, t, stmts, start, w);
                let continuation = semantic_continuation(&stmts[start + w..], outer_continuation);
                if let Some(u) = try_unify_cps_site(t, raw, &plain, &continuation, current_func) {
                    let live = tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals);
                    if !live {
                        record_site(&mut site, &mut ambiguous, w, &u, None);
                    }
                }
            }
        }
        if t.cps_loop_return
            && let Some((unflagged, flags)) = unflag_loop_exits(raw)
            && canon_top_len(&unflagged, true) == kc
            && charge_window(t, &unflagged)
        {
            let folded = canon_recurse(canon_top(&unflagged, true), true);
            if let Some(u) = try_unify_site_any(t, &folded, current_func) {
                let mut dead = |set: &FxHashSet<RcLocal>| !tail_has_live(last_occ, stmts, i, start + w, set);
                if dead(&u.callee_locals) && dead(&flags) {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                }
            }
        }
        if t.returns.is_empty()
            && let Some(ret) = value_tail_ret(stmts, start, w, is_func_tail)
        {
            let rewritten = rewrite_return_to_void(raw, &ret);
            if canon_top_len(&rewritten, true) == kc && charge_window(t, &rewritten) {
                let folded = canon_recurse(canon_top(&rewritten, true), true);
                if let Some(u) = try_unify_site_any(t, &folded, current_func) {
                    if !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals) {
                        record_site(&mut site, &mut ambiguous, w, &u, None);
                    }
                }
            }
        }
        if t.returns.is_empty()
            && let Some(ret) = arm_tail_ret(stmts, start, w, is_func_tail)
        {
            let rewritten = rewrite_return_to_void(raw, &ret);
            if canon_top_len(&rewritten, true) == kc && charge_window(t, &rewritten) {
                let folded = canon_recurse(canon_top(&rewritten, true), true);
                if let Some(u) = try_unify_site_any(t, &folded, current_func) {
                    if !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals) {
                        record_site(&mut site, &mut ambiguous, w, &u, Some(&ret));
                    }
                }
            }
        }
        if loop_tail
            && stmts[start + w..].iter().all(is_match_trivia)
            && continues_as_returns_shape(raw)
            && let Some(returning) = continues_as_returns(raw)
            && canon_top_len(&returning, true) == kc
            && charge_window(t, &returning)
        {
            let folded = canon_recurse(canon_top(&returning, true), true);
            if let Some(u) = try_unify_site_any(t, &folded, current_func)
                && !tail_has_live(last_occ, stmts, i, start + w, &u.callee_locals)
            {
                record_site(&mut site, &mut ambiguous, w, &u, None);
            }
        }
    }
    if ambiguous {
        return None;
    }
    let Some(site) = site else {
        return match_assigned_results(stmts, start, t, is_func_body_top, last_occ, current_func);
    };
    let mut results = site.unified.returned.clone();
    while results.len() > 1
        && !tail_has_live(last_occ, stmts, start, start + site.width, &FxHashSet::from_iter([results.last().unwrap().clone()]))
    {
        results.pop();
    }
    Some(Hit { tail_ret: site.tail_ret, ..Hit::call(t, (start - i) + site.width, site.unified, results) })
}

fn match_assigned_results(
    stmts: &[Statement],
    start: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    if t.returns.is_empty() {
        return None;
    }
    let kc = t.pat.len();
    let max_w = raw_width_for_effective(stmts, start, t.pat_spine_len + 1);
    let mut found = None;
    for w in kc..=max_w {
        if is_func_body_top && start == 0 && start + w == stmts.len() {
            continue;
        }
        let raw = &stmts[start..start + w];
        if canon_top_len(raw, true) != kc || block_has_return(raw) {
            continue;
        }
        let mut declared = FxHashSet::default();
        collect_declared_locals(raw, &mut declared);
        let mut taken: Vec<(usize, RcLocal)> = Vec::new();
        let window: Vec<Statement> = raw
            .iter()
            .enumerate()
            .map(|(at, statement)| match statement {
                Statement::Assign(store)
                    if !store.prefix
                        && !store.parallel
                        && !store.compound
                        && let ([LValue::Local(local)], [_]) = (store.left.as_slice(), store.right.as_slice())
                        && !declared.contains(local)
                        && !taken.iter().any(|(_, other)| other == local) =>
                {
                    taken.push((at, local.clone()));
                    Assign { prefix: true, ..store.clone() }.into()
                }
                other => other.clone(),
            })
            .collect();
        if taken.is_empty() || !charge_window(t, &window) {
            continue;
        }
        let window = canon_recurse(canon_top(&window, true), true);
        let Some(u) = try_unify_site_any(t, &window, current_func) else { continue };
        let assigned = u.returned.iter().take_while(|result| taken.iter().any(|(_, local)| local == *result)).count();
        let honest = assigned == taken.len()
            && taken.iter().all(|(at, local)| {
                t.captures.uncaptured(local)
                    && !block_reads_local(&raw[..*at], local)
                    && !matches!(&raw[*at], Statement::Assign(store) if reads_local(&store.right[0], local))
            })
            && !tail_has_live(last_occ, stmts, start, start + w, &u.returned[assigned..].iter().cloned().collect())
            && !tail_has_live(last_occ, stmts, start, start + w, &u.callee_locals);
        if !honest {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let results = u.returned[..assigned].to_vec();
        found = Some(Hit { assign: true, ..Hit::call(t, w, u, results) });
    }
    found
}

fn continues_as_returns_shape(stmts: &[Statement]) -> bool {
    fn walk(stmts: &[Statement], found: &mut bool) -> bool {
        stmts.iter().all(|statement| match statement {
            Statement::Continue(_) => {
                *found = true;
                true
            }
            Statement::Break(_) | Statement::Return(_) | Statement::Goto(_) | Statement::Label(_) => false,
            Statement::If(branch) => walk(&branch.then_block.lock().0, found) && walk(&branch.else_block.lock().0, found),
            other => !statement_has_return(other),
        })
    }
    let mut found = false;
    let shaped = walk(stmts, &mut found) && found;
    debug_assert_eq!(shaped, continues_as_returns(stmts).is_some());
    shaped
}

struct WindowGrowth {
    start: usize,
    end: usize,
    real: usize,
    last_void: bool,
    first_guard: Option<usize>,
    has_return: bool,
    last: Option<usize>,
    before_last: Option<usize>,
}

impl WindowGrowth {
    fn new(stmts: &[Statement], start: usize, width: usize) -> Self {
        let mut grown = Self {
            start,
            end: start,
            real: 0,
            last_void: false,
            first_guard: None,
            has_return: false,
            last: None,
            before_last: None,
        };
        grown.extend_to(stmts, (start + width.saturating_sub(1)).min(stmts.len()));
        grown
    }

    fn extend_to(&mut self, stmts: &[Statement], end: usize) -> (usize, bool) {
        for (k, statement) in stmts[self.end..end].iter().enumerate() {
            self.has_return |= statement_has_return(statement);
            if is_match_trivia(statement) {
                continue;
            }
            if self.first_guard.is_none() && is_foldable_guard(statement) {
                self.first_guard = Some(self.real);
            }
            self.last_void = matches!(statement, Statement::Return(r) if r.values.is_empty());
            self.real += 1;
            self.before_last = self.last;
            self.last = Some(self.end + k);
        }
        self.end = self.end.max(end);
        let effective = self.real - usize::from(self.last_void);
        let distributed = !self.last_void
            && matches!((self.before_last, self.last), (Some(before), Some(last))
                if matches!(&stmts[before], Statement::If(f) if distributes_return(f, std::slice::from_ref(&stmts[last]))));
        let len = match self.first_guard {
            Some(guard) if guard + 1 < effective => guard + 1,
            _ if distributed => effective - 1,
            _ => effective,
        };
        debug_assert_eq!(len, canon_top_len(&stmts[self.start..end], true));
        debug_assert_eq!(self.has_return, block_has_return(&stmts[self.start..end]));
        (len, self.has_return)
    }
}

fn block_has_closure(stmts: &[Statement]) -> bool {
    stmts.iter().any(|statement| {
        let mut found = false;
        statement.traverse_rvalues_ref(&mut |value| found |= matches!(value, RValue::Closure(_)));
        found
            || match statement {
                Statement::If(branch) => {
                    block_has_closure(&branch.then_block.lock().0) || block_has_closure(&branch.else_block.lock().0)
                }
                Statement::While(node) => block_has_closure(&node.block.lock().0),
                Statement::Repeat(node) => block_has_closure(&node.block.lock().0),
                Statement::NumericFor(node) => block_has_closure(&node.block.lock().0),
                Statement::GenericFor(node) => block_has_closure(&node.block.lock().0),
                _ => false,
            }
    })
}

fn continues_as_returns(stmts: &[Statement]) -> Option<Vec<Statement>> {
    fn rewrite(stmts: &[Statement], found: &mut bool) -> Option<Vec<Statement>> {
        stmts
            .iter()
            .map(|statement| match statement {
                Statement::Continue(_) => {
                    *found = true;
                    Some(Statement::Return(Return::default()))
                }
                Statement::Break(_) | Statement::Return(_) | Statement::Goto(_) | Statement::Label(_) => None,
                Statement::If(branch) => Some(
                    If::new(
                        branch.condition.clone(),
                        Block(rewrite(&branch.then_block.lock().0, found)?),
                        Block(rewrite(&branch.else_block.lock().0, found)?),
                    )
                    .into(),
                ),
                other if statement_has_return(other) => None,
                other => Some(other.clone()),
            })
            .collect()
    }
    let mut found = false;
    let rewritten = rewrite(stmts, &mut found)?;
    found.then_some(rewritten)
}

fn match_value(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    canon_cache: &mut CanonCache,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let Some(r) = result_decl(&stmts[i]) else {
        return match_declared_value(stmts, i, i, t, is_func_body_top, last_occ, current_func, &SitePrefix::new(&[]));
    };
    let kc = t.pat.len();
    let body_start = i + 1;
    let max_w = raw_width_for_effective(stmts, body_start, t.pat_raw_len + 1);
    let mut site: Option<Site> = None;
    let mut ambiguous = false;
    let shorter = may_specialize(t);
    for w in if shorter { 1 } else { kc }..=max_w {
        if is_func_body_top && i == 0 && body_start + w == stmts.len() {
            continue;
        }
        let region = &stmts[body_start..body_start + w];
        // return-safety scan. Both are pure `continue` gates, so the order is
        let top_len = canon_top_len(region, true);
        if top_len != kc {
            if shorter && top_len < kc && top_len >= t.specialized_floor && !block_has_return(region) {
                let cwin = canon_window(canon_cache, t, stmts, body_start, w);
                if charge_unify(t, &cwin)
                    && let Some(u) = try_unify_specialized_site(t, &cwin, current_func)
                    && u.result.as_ref() == Some(&r)
                    && !u.callee_locals.contains(&r)
                    && !block_reads_local(region, &r)
                    && !tail_has_live(last_occ, stmts, i, body_start + w, &u.callee_locals)
                {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                }
            }
            continue;
        }
        if block_has_return(region) {
            continue;
        }
        let cwin = if plain_kinds_may_match(t, region) {
            canon_window(canon_cache, t, stmts, body_start, w)
        } else {
            Window::default()
        };
        let attempts: [(Window, Option<Vec<Statement>>); 2] = [
            (cwin, None),
            match alias_result_leaves(region, &r, t.captures.uncaptured(&r)) {
                Some(rw) if !block_has_return(&rw) && canon_top_len(&rw, true) == kc && charge_window(t, &rw) => (
                    Window::owned(canon_recurse(canon_top(&rw, true), true)),
                    Some(rw),
                ),
                _ => (Window::default(), None),
            },
        ];
        let seed = Bindings { elide_nil: true, ..Bindings::default() };
        if let Some(u) = unify_loop_exits(t, region, &r, seed, current_func)
            && !u.callee_locals.contains(&r)
            && !block_reads_local(region, &r)
            && !tail_has_live(last_occ, stmts, i, body_start + w, &u.callee_locals)
        {
            record_site(&mut site, &mut ambiguous, w, &u, None);
        }
        for (idx, (cw, rewritten)) in attempts.iter().enumerate() {
            if (idx == 0 && cw.is_empty()) || (idx == 1 && rewritten.is_none()) {
                continue;
            }
            let region_eff: &[Statement] = rewritten.as_deref().unwrap_or(region);
            if let Some(u) = try_unify_declared_result(t, cw, current_func) {
                if u.result.as_ref() == Some(&r)
                    && !u.callee_locals.contains(&r)
                    && !block_reads_local(region_eff, &r)
                    && !tail_has_live(last_occ, stmts, i, body_start + w, &u.callee_locals)
                {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                }
            }
        }
    }
    if ambiguous {
        return None;
    }
    let Some(site) = site else {
        return match_short_circuit(stmts, i, &r, t, is_func_body_top, last_occ, current_func);
    };
    Some(Hit::call(t, 1 + site.width, site.unified, vec![r]))
}

fn match_short_circuit(
    stmts: &[Statement],
    i: usize,
    r: &RcLocal,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let at = nth_effective_index(stmts, i + 1, 0)?;
    let Statement::If(branch) = &stmts[at] else { return None };
    let RValue::Binary(or) = &branch.condition else { return None };
    if or.operation != BinaryOperation::Or || !crate::binary::is_boolean(&or.left) || reads_local(&or.left, r) {
        return None;
    }
    let stores_true = {
        let then = branch.then_block.lock();
        let mut real = then.0.iter().filter(|s| !is_match_trivia(s));
        matches!((real.next(), real.next()), (Some(Statement::Assign(store)), None)
            if is_plain_local_write(store, r) && !store.compound
                && matches!(store.right[0], RValue::Literal(Literal::Boolean(true))))
    };
    if !stores_true || (is_func_body_top && i == 0 && at + 1 == stmts.len()) {
        return None;
    }
    let region = vec![Statement::If(If::new(
        or.right.as_ref().clone(),
        Block(branch.then_block.lock().0.clone()),
        Block(branch.else_block.lock().0.clone()),
    ))];
    if canon_top_len(&region, true) != t.pat.len() || block_has_return(&region) || !charge_window(t, &region) {
        return None;
    }
    let u = try_unify_site_any(t, &canon_recurse(canon_top(&region, true), true), current_func)?;
    let complete = u.result.as_ref() == Some(r)
        && !u.callee_locals.contains(r)
        && !block_reads_local(&stmts[at..=at], r)
        && !tail_has_live(last_occ, stmts, i, at + 1, &u.callee_locals);
    if !complete {
        return None;
    }
    let value = Binary::new(or.left.as_ref().clone(), hosted_call(t, u.args.clone(), false), BinaryOperation::Or);
    let mut declaration = Assign::new(vec![LValue::Local(r.clone())], vec![value.into()]);
    declaration.prefix = true;
    let partial = Some(region.iter().map(dbg_stmt_node_count).sum::<usize>().saturating_sub(u.args.iter().map(value_nodes).sum()));
    Some(Hit { host: Some(declaration.into()), partial, mode: "site_short_circuit", ..Hit::call(t, at + 1 - i, u, Vec::new()) })
}

fn match_returned_value(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    canon_cache: &mut CanonCache,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    if !t.single_valued || t.loop_exit_at.is_some() || !t.returns.is_empty() || t.falls_off {
        return None;
    }
    let end = stmts.len();
    let kc = t.pat.len();
    if !canon_cache.returns(stmts) || !return_window_may_fit(&stmts[i..end], kc) {
        return None;
    }
    let whole_body = is_func_body_top && i == 0;
    let mut attempt = |window: &[Statement], before: &[RValue], canon_cache: &mut CanonCache| -> Option<Hit> {
        if whole_body && before.is_empty() {
            return None;
        }
        if !block_always_returns(window) || leading_statement_refused(t, window) || leading_condition_refused(t, window) {
            return None;
        }
        if before.is_empty() {
            if canon_cache.returned_shape(window) != Some(kc)
                || t.search.exhausted()
                || !t.search.spend(canon_cache.returned_nodes(window))
            {
                return None;
            }
        } else {
            if block_has_void_return(window) || has_depth_zero_loop_control(window, 0)
                || canon_top_len(window, true) != kc || !charge_window(t, window)
            {
                return None;
            }
        }
        let mut real = window.iter().filter(|statement| !is_match_trivia(statement));
        let built;
        let canonical: &[Statement] = match (real.next(), real.next()) {
            (Some(ret @ Statement::Return(_)), None) => std::slice::from_ref(ret),
            _ => {
                built = if before.is_empty() {
                    canon_cache.returned(stmts, i)
                } else {
                    Window::owned(canon_recurse(canon_top(window, true), true))
                };
                &built
            }
        };
        if !charge_unify(t, canonical) {
            return None;
        }
        let u = match try_unify_seeded(t, canonical, current_func, Bindings { returning: true, ..Bindings::default() }) {
            Some(u) => u,
            None if before.is_empty() && may_specialize(t) => {
                let result = RcLocal::default();
                let stores = returns_as_stores(canonical, &result)?;
                let mut u = try_unify_specialized_site(t, &stores, current_func)?;
                if u.result.as_ref() != Some(&result) {
                    return None;
                }
                u.result = None;
                u
            }
            None => return None,
        };
        if u.result.is_some() || tail_has_live(last_occ, stmts, i, end, &u.callee_locals) {
            return None;
        }
        if !before.is_empty() {
            let mut written = FxHashSet::default();
            collect_written(window, &mut written);
            let stable = |value: &RValue| match value {
                RValue::Literal(_) => true,
                RValue::Local(local) => {
                    !written.contains(local) && !u.callee_locals.contains(local) && !t.captures.closure_written(local)
                }
                _ => false,
            };
            if !before.iter().all(stable) {
                return refused("returned_before_unstable");
            }
        }
        let mode = if before.is_empty() { "site_returned" } else { "site_returned_tuple" };
        Some(Hit { returns_value: true, returned_before: before.to_vec(), mode, ..Hit::call(t, end - i, u, Vec::new()) })
    };
    if let Some(hit) = attempt(&stmts[i..end], &[], canon_cache) {
        return Some(hit);
    }
    let prefix = canon_cache.returned_prefix(stmts, i)?;
    let (stripped, before) = prefix.as_ref();
    attempt(stripped, before, canon_cache)
}

fn returned_before(stmts: &[Statement]) -> Option<(Vec<Statement>, Vec<RValue>)> {
    fn cut(stmts: &[Statement], before: &mut Option<Vec<RValue>>) -> Option<Vec<Statement>> {
        let mut out = Vec::with_capacity(stmts.len());
        for statement in stmts {
            match statement {
                Statement::Return(ret) => {
                    let (last, values) = ret.values.split_last()?;
                    if values.is_empty() || !values.iter().all(|v| matches!(v, RValue::Local(_) | RValue::Literal(_))) {
                        return None;
                    }
                    match before {
                        Some(seen) if seen.len() != values.len() || !seen.iter().zip(values).all(|(a, b)| rvalue_exact_eq(a, b)) => return None,
                        Some(_) => {}
                        None => *before = Some(values.to_vec()),
                    }
                    out.push(Statement::Return(Return::new(vec![last.clone()])));
                }
                Statement::If(branch) => out.push(
                    If::new(
                        branch.condition.clone(),
                        Block(cut(&branch.then_block.lock().0, before)?),
                        Block(cut(&branch.else_block.lock().0, before)?),
                    )
                    .into(),
                ),
                other if statement_has_return(other) => return None,
                other => out.push(other.clone()),
            }
        }
        Some(out)
    }
    fn first_arity(stmts: &[Statement]) -> Option<usize> {
        stmts.iter().find_map(|statement| match statement {
            Statement::Return(ret) => Some(ret.values.len()),
            Statement::If(branch) => first_arity(&branch.then_block.lock().0).or_else(|| first_arity(&branch.else_block.lock().0)),
            _ => None,
        })
    }
    if first_arity(stmts)? < 2 {
        return None;
    }
    let mut before = None;
    let stripped = cut(stmts, &mut before)?;
    Some((stripped, before?))
}

fn leading_condition_refused(t: &Target, stmts: &[Statement]) -> bool {
    let (Some(Statement::If(pattern)), Some(Statement::If(head))) = (t.pat.first(), stmts.iter().find(|s| !is_match_trivia(s))) else {
        return false;
    };
    let refused = |condition: &RValue| unify_rvalue(&t.ctx(), &pattern.condition, condition, &mut Bindings::default()).is_err();
    if !refused(&head.condition) {
        return false;
    }
    let negated = negate_canon(head.condition.clone());
    if !refused(&negated) {
        return false;
    }
    refused(&negate_canon(negated))
}

fn return_window_may_fit(stmts: &[Statement], kc: usize) -> bool {
    let mut seen = 0;
    for statement in stmts.iter().filter(|s| !is_match_trivia(s)) {
        if seen < kc && is_foldable_guard(statement) {
            return true;
        }
        seen += 1;
        if seen >= kc + 2 {
            return false;
        }
    }
    true
}

fn block_has_void_return(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::Return(r) => r.values.is_empty(),
        Statement::If(f) => block_has_void_return(&f.then_block.lock().0) || block_has_void_return(&f.else_block.lock().0),
        Statement::While(w) => block_has_void_return(&w.block.lock().0),
        Statement::Repeat(r) => block_has_void_return(&r.block.lock().0),
        Statement::NumericFor(nf) => block_has_void_return(&nf.block.lock().0),
        Statement::GenericFor(gf) => block_has_void_return(&gf.block.lock().0),
        _ => false,
    })
}

fn match_assigned_value(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    canon_cache: &mut CanonCache,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    if t.loop_exit_at.is_some() || !t.returns.is_empty() {
        return None;
    }
    let whole = !leading_statement_refused(t, &stmts[i..]);
    let shorter = may_specialize(t);
    if !whole && !shorter {
        return None;
    }
    let returned = if shorter { returned_kinds(&t.pat) } else { 0 };
    let kc = t.pat.len();
    let max_w = raw_width_for_effective(stmts, i, t.pat_raw_len + 1);
    let mut site: Option<Site> = None;
    let mut ambiguous = false;
    let mut declared = false;
    let narrowest = if shorter { 1 } else { kc };
    let mut grown = WindowGrowth::new(stmts, i, narrowest);
    for w in narrowest..=max_w {
        let (top_len, has_return) = grown.extend_to(stmts, i + w);
        if is_func_body_top && i == 0 && i + w == stmts.len() {
            continue;
        }
        let region = &stmts[i..i + w];
        if top_len != kc || has_return {
            if shorter && top_len < kc && top_len >= t.specialized_floor && !has_return
                && let Some(result) = terminal_store(region)
                && stored_kind_may_match(region, returned)
            {
                let cwin = canon_window(canon_cache, t, stmts, i, w);
                let seed = Bindings { result: Some(result.clone()), assigned: true, ..Bindings::default() };
                if charge_unify(t, &cwin)
                    && let Some(u) = try_seeded_specialization(t, &cwin, current_func, &seed)
                    && u.result.as_ref() == Some(&result)
                    && !u.callee_locals.contains(&result)
                    && !tail_has_live(last_occ, stmts, i, i + w, &u.callee_locals)
                    && !(t.lines.as_ref().is_some_and(|lines| lines.absent(current_func, t.proto)))
                {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                }
            }
            continue;
        }
        if !whole {
            continue;
        }
        let Some(result) = terminal_store(region) else { continue };
        let seed = Bindings { assigned: true, ..Bindings::default() };
        if let Some(u) = unify_loop_exits(t, region, &result, seed, current_func)
            && !u.callee_locals.contains(&result)
            && !tail_has_live(last_occ, stmts, i, i + w, &u.callee_locals)
        {
            record_site(&mut site, &mut ambiguous, w, &u, None);
            continue;
        }
        if !plain_kinds_may_match(t, region) {
            continue;
        }
        let cwin = canon_window(canon_cache, t, stmts, i, w);
        for elided in std::iter::once(None).chain(t.identity_params.iter().map(Some)) {
            if cwin.is_empty() || !charge_unify(t, &cwin) {
                break;
            }
            let mut seed = Bindings { result: Some(result.clone()), assigned: true, ..Bindings::default() };
            if let Some(param) = elided {
                seed.params.insert(param.clone(), RValue::Local(result.clone()));
                seed.elide = Some(param.clone());
            }
            if let Some(u) = try_unify_seeded(t, &cwin, current_func, seed)
                && !u.callee_locals.contains(&result)
                && !tail_has_live(last_occ, stmts, i, i + w, &u.callee_locals)
            {
                record_site(&mut site, &mut ambiguous, w, &u, None);
            }
        }
        if site.is_none()
            && elided_declaration(region, &result)
            && !closures_capture_any(region, std::slice::from_ref(&result))
            && !t.captures.closure_written(&result)
            && !cwin.is_empty()
            && charge_unify(t, &cwin)
            && let Some(mut u) = try_unify_seeded(t, &cwin, current_func, Bindings { result: Some(result.clone()), ..Bindings::default() })
            && u.result.as_ref() == Some(&result)
        {
            u.callee_locals.remove(&result);
            if !tail_has_live(last_occ, stmts, i, i + w, &u.callee_locals) {
                record_site(&mut site, &mut ambiguous, w, &u, None);
                declared = true;
            }
        }
    }
    if ambiguous {
        return None;
    }
    let site = site?;
    let result = site.unified.result.clone()?;
    Some(Hit { assign: !declared, ..Hit::call(t, site.width, site.unified, vec![result]) })
}

fn elided_declaration(region: &[Statement], local: &RcLocal) -> bool {
    region.iter().any(|statement| {
        matches!(statement, Statement::Assign(declaration)
            if declaration.prefix && declaration.left.iter().any(|left| matches!(left, LValue::Local(declared) if declared == local)))
    })
}

fn returned_kinds(stmts: &[Statement]) -> u32 {
    fn value(returned: &RValue) -> u32 {
        match returned {
            RValue::Local(_) => u32::MAX,
            RValue::Binary(binary) if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) => {
                kind_bit(returned) | value(&binary.left) | value(&binary.right)
            }
            RValue::IfExpression(select) => kind_bit(returned) | value(&select.then_value) | value(&select.else_value),
            _ => kind_bit(returned),
        }
    }
    stmts.iter().fold(0, |kinds, statement| kinds | match statement {
        Statement::Return(ret) => ret.values.iter().fold(0, |kinds, returned| kinds | value(returned)),
        other => nested_blocks(other).iter().fold(0, |kinds, block| kinds | returned_kinds(&block.lock().0)),
    })
}

fn stored_kind_may_match(stmts: &[Statement], returned: u32) -> bool {
    match stmts.iter().rev().find(|statement| !is_match_trivia(statement)) {
        Some(Statement::Assign(assign)) => assign.right.first().is_some_and(|stored| kind_bit(stored) & returned != 0),
        _ => true,
    }
}

fn terminal_store(stmts: &[Statement]) -> Option<RcLocal> {
    match stmts.iter().rev().find(|statement| !is_match_trivia(statement))? {
        Statement::Assign(assign)
            if !assign.prefix && !assign.parallel && !assign.compound && assign.left.len() == 1 && assign.right.len() == 1 =>
        {
            assign.left[0].as_local().cloned()
        }
        Statement::If(branch) => {
            terminal_store(&branch.then_block.lock().0).or_else(|| terminal_store(&branch.else_block.lock().0))
        }
        _ => None,
    }
}

fn assign_head_may_match(t: &Target, head: Option<&Statement>, head_key: Option<u64>) -> bool {
    let Some(head) = head else { return false };
    let kinds = match (&t.pat[0], head) {
        (Statement::Return(_), Statement::Assign(_) | Statement::If(_)) | (Statement::Assign(_), Statement::If(_)) => true,
        (pattern, site) => std::mem::discriminant(pattern) == std::mem::discriminant(site),
    };
    kinds && !matches!((head_key, t.pat0_anchor_key), (Some(site), Some(pattern)) if site != pattern)
}

fn absorb_arguments(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    mut hit: Hit,
    last_occ: &mut Liveness,
    is_func_body_top: bool,
) -> Option<Hit> {
    let end = i + hit.consume;
    let result: Option<RcLocal> = if hit.assign && hit.results.len() == 1 {
        hit.results.first().cloned()
    } else if hit.results.is_empty() && hit.host.is_none() {
        t.returns_parameter
            .as_ref()
            .and_then(|param| t.param_order.iter().position(|p| p == param))
            .and_then(|at| hit.args.get(at))
            .and_then(RValue::as_local)
            .cloned()
    } else {
        None
    };
    let reads = |value: &RValue, local: &RcLocal| value.any_local_read(&mut |read| read == local);
    let mut taken: Vec<(usize, RcLocal, RValue)> = Vec::new();
    let mut declared = None;
    let mut start = i;
    let into_host = hit.placeholder.is_some();
    let mut below = if hit.host.is_some() && !into_host && !hit.host_inert { 0 } else { hit.first_moved.unwrap_or(usize::MAX) };
    let host_reads = |local: &RcLocal| {
        hit.host.as_ref().is_some_and(|host| {
            let in_call = if into_host {
                0
            } else {
                hit.args.iter().map(|arg| usize::from(matches!(arg, RValue::Local(read) if read == local)) + arg_nested_reads(arg, local)).sum()
            };
            count_local_reads(std::slice::from_ref(host), local) > in_call
        })
    };
    let mut spread: Option<(usize, RValue)> = None;
    while let Some(k) = (0..start).rev().find(|&k| !is_match_trivia(&stmts[k])) {
        let Statement::Assign(declaration) = &stmts[k] else { break };
        if spread.is_none()
            && taken.is_empty()
            && let Some(at) = vararg_spread(declaration, &hit.args, &mut |local| {
                tail_has_live(last_occ, stmts, i, end, &FxHashSet::from_iter([local.clone()])) || host_reads(local)
            })
            && at < below
            && !hit.written.iter().any(|&written| written >= at)
            && t.param_order.iter().skip(at + declaration.left.len()).all(|param| t.unread.contains(param))
            && !(is_func_body_top && k == 0 && end == stmts.len())
        {
            spread = Some((at, crate::untruncated(declaration.right[0].clone())));
            below = at;
            start = k;
            continue;
        }
        let ([LValue::Local(local)], [init]) = (declaration.left.as_slice(), declaration.right.as_slice()) else { break };
        if !declaration.prefix || declaration.parallel || declaration.compound || matches!(init, RValue::Closure(_)) {
            break;
        }
        let Some(at) = hit.args.iter().position(|arg| matches!(arg, RValue::Local(read) if read == local)) else { break };
        if declared_by_source(local, init, t.param_order.get(at))
            || matches!(init, RValue::Binary(binary) if binary.operation == BinaryOperation::And)
        {
            break;
        }
        let read_elsewhere = hit.args.iter().enumerate().any(|(other, arg)| other != at && reads(arg, local))
            || taken.iter().any(|(_, _, later)| reads(later, local))
            || host_reads(local)
            || count_local_reads(&t.pat, local) > 0;
        if at >= below || read_elsewhere || (is_func_body_top && k == 0 && end == stmts.len()) {
            break;
        }
        let alive = tail_has_live(last_occ, stmts, i, end, &FxHashSet::from_iter([local.clone()]));
        if alive {
            if result.as_ref() != Some(local) {
                break;
            }
            declared = Some(local.clone());
        }
        taken.push((at, local.clone(), init.clone()));
        below = at;
        start = k;
    }
    if into_host
        && let Some(k) = (0..start).rev().find(|&k| !is_match_trivia(&stmts[k]))
        && let Statement::Assign(declaration) = &stmts[k]
        && let ([LValue::Local(base)], [address]) = (declaration.left.as_slice(), declaration.right.as_slice())
        && declaration.prefix
        && !declaration.parallel
        && !declaration.compound
        && !matches!(address, RValue::Local(_) | RValue::Closure(_))
        && !declared_by_source(base, address, None)
        && !(is_func_body_top && k == 0 && end == stmts.len())
        && let Some(Statement::Assign(store)) = &hit.host
        && let [LValue::Index(index)] = store.left.as_slice()
        && matches!((index.left.as_ref(), index.right.as_ref()), (RValue::Local(read), RValue::Literal(_)) if read == base)
        && count_local_reads(std::slice::from_ref(hit.host.as_ref().unwrap()), base) == 1
        && !hit.args.iter().any(|arg| reads(arg, base))
        && !taken.iter().any(|(_, _, init)| reads(init, base))
        && !tail_has_live(last_occ, stmts, i, end, &FxHashSet::from_iter([base.clone()]))
    {
        let address = crate::untruncated(address.clone());
        if let Some(Statement::Assign(store)) = &mut hit.host
            && let [LValue::Index(index)] = store.left.as_mut_slice()
        {
            *index.left = address;
        }
        start = k;
    }
    let result_taken = result.as_ref().is_some_and(|result| taken.iter().any(|(_, local, _)| local == result));
    let taken_at: Vec<usize> = taken.iter().map(|(at, ..)| *at).collect();
    let found_args = hit.args.clone();
    for (at, _, init) in taken {
        hit.args[at] = crate::untruncated(init);
    }
    if let Some((at, varargs)) = spread {
        hit.args.truncate(at);
        hit.args.push(varargs);
        hit.read_arity = hit.args.len();
    }
    fill_left_out(&mut hit.args, hit.read_arity);
    if !taken_at.is_empty()
        && !into_host
        && let Some(host) = &mut hit.host
    {
        let (f_local, args) = (hit.f_local.clone(), hit.args.clone());
        let mut replaced = false;
        host.traverse_rvalues(&mut |value| {
            if let RValue::Call(call) | RValue::Select(Select::Call(call)) = value
                && !replaced
                && matches!(call.value.as_ref(), RValue::Local(callee) if *callee == f_local)
                && args_vec_eq(&call.arguments, &found_args)
            {
                call.arguments = args.clone();
                replaced = true;
            }
        });
        if !replaced {
            return refused("hosted_call_not_found");
        }
    }
    for &at in hit.written.iter().filter(|at| !taken_at.contains(at)) {
        let Some(RValue::Local(local)) = hit.args.get(at) else { return refused("written_parameter_unbound") };
        let private = t.captures.uncaptured(local)
            || hit.host.as_ref().is_some_and(|host| private_to_copy(stmts, i, end, host, usize::from(hit.placeholder.is_none()), local));
        let handed_back = result.as_ref() == Some(local) && tail_has_live(last_occ, stmts, i, end, &FxHashSet::from_iter([local.clone()]));
        if !private || handed_back || hit.args.iter().enumerate().any(|(other, arg)| other != at && reads(arg, local)) {
            return refused("written_parameter_unbound");
        }
    }
    match declared {
        Some(local) => {
            hit.results = vec![local];
            hit.assign = false;
        }
        None if hit.assign && result_taken => {
            hit.results.clear();
            hit.assign = false;
        }
        None => {}
    }
    hit.absorbed = i - start;
    Some(hit)
}

fn vararg_spread(declaration: &Assign, args: &[RValue], live: &mut dyn FnMut(&RcLocal) -> bool) -> Option<usize> {
    if !declaration.prefix || declaration.parallel || declaration.compound
        || !matches!(declaration.right.as_slice(), [RValue::VarArg(_) | RValue::Select(Select::VarArg(_))])
    {
        return None;
    }
    let locals: Vec<&RcLocal> = declaration.left.iter().map(LValue::as_local).collect::<Option<_>>()?;
    let (j, at) = locals.iter().enumerate().find_map(|(j, local)| {
        args.iter().position(|arg| matches!(arg, RValue::Local(read) if read == *local)).map(|at| (j, at))
    })?;
    let at = at.checked_sub(j)?;
    if at + locals.len() < args.len() {
        return None;
    }
    let read_by_others = |local: &RcLocal, own: usize| {
        args.iter().enumerate().any(|(other, arg)| other != own && arg.any_local_read(&mut |read| read == local))
    };
    locals.iter().enumerate().all(|(j, local)| {
        let own = at + j;
        let in_place = match args.get(own) {
            Some(RValue::Local(read)) => read == *local,
            Some(RValue::Literal(Literal::Nil)) | None => !args.iter().any(|arg| arg.any_local_read(&mut |read| read == *local)),
            Some(_) => false,
        };
        in_place && !read_by_others(local, own) && !live(local)
    })
    .then_some(at)
}

fn private_to_copy(stmts: &[Statement], i: usize, end: usize, host: &Statement, calls: usize, local: &RcLocal) -> bool {
    let declared = stmts[..i].iter().any(|statement| {
        matches!(statement, Statement::Assign(declaration)
            if declaration.prefix && declaration.left.iter().any(|left| matches!(left, LValue::Local(l) if l == local)))
    });
    let mut written = FxHashSet::default();
    collect_written(&stmts[end..], &mut written);
    collect_written(std::slice::from_ref(host), &mut written);
    declared
        && !written.contains(local)
        && count_local_reads(std::slice::from_ref(host), local) == calls
        && count_local_reads(&stmts[..i], local) + count_local_reads(&stmts[end..], local) == 0
}

fn declared_by_source(local: &RcLocal, init: &RValue, param: Option<&RcLocal>) -> bool {
    if crate::inline_temps::is_service_or_require_handle(init) {
        return true;
    }
    if !local.preserve_binding() {
        return false;
    }
    let parameter = param.and_then(|param| param.0.lock().source_name().map(str::to_owned));
    let local = local.0.lock();
    local.4.conditional_result || local.2.iter().any(|binding| parameter.as_deref() != Some(binding.name.as_str()))
}

fn match_value_loop(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let pre_len = t.loop_exit_at?;
    let looped = nth_effective_index(stmts, i, pre_len + 2)?;
    if std::mem::discriminant(&stmts[looped]) != std::mem::discriminant(&t.pat[pre_len]) {
        return None;
    }
    let first = nth_effective_index(stmts, i, pre_len)?;
    let second = nth_effective_index(stmts, first + 1, 0)?;
    let (result, flag) = match (result_decl(&stmts[first]), flag_decl(&stmts[second])) {
        (Some(result), Some(flag)) => (result, flag),
        _ => (result_decl(&stmts[second])?, flag_decl(&stmts[first])?),
    };
    let guard = nth_effective_index(stmts, looped + 1, 0).filter(|&g| {
        matches!(&stmts[g], Statement::If(branch) if matches!(&branch.condition, RValue::Local(read) if *read == flag))
    });
    let end = guard.map_or(looped, |g| g) + 1;
    if is_func_body_top && i == 0 && end == stmts.len() {
        return None;
    }
    if block_has_return(&stmts[i..end]) {
        return None;
    }
    let window = unflag_value_loop(&stmts[i..first], &stmts[looped], guard.map(|g| &stmts[g]), &result, &flag)?;
    if canon_top_len(&window, true) != t.pat.len() || !charge_window(t, &window) {
        return None;
    }
    let u = try_unify_site_any(t, &canon_recurse(canon_top(&window, true), true), current_func)?;
    let mut dead = |set: &FxHashSet<RcLocal>| !tail_has_live(last_occ, stmts, i, end, set);
    let complete = u.result.as_ref() == Some(&result)
        && !u.callee_locals.contains(&result)
        && !u.callee_locals.contains(&flag)
        && !block_reads_local(&window, &result)
        && dead(&u.callee_locals)
        && dead(&FxHashSet::from_iter([flag]));
    complete.then(|| Hit::call(t, end - i, u, vec![result]))
}

fn match_own_local_loop(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let [prefix @ .., looped, Statement::Return(ret)] = t.pat.as_slice() else { return None };
    let [RValue::Local(own)] = ret.values.as_slice() else { return None };
    let k = prefix.iter().position(|statement| {
        matches!(statement, Statement::Assign(declaration) if declaration.prefix && matches!(declaration.left.as_slice(), [LValue::Local(local)] if local == own))
    });
    let declared = match k {
        Some(k) => nth_effective_index(stmts, i, k)?,
        None if t.written_params.contains(own) => (0..i).rev().find(|&at| !is_match_trivia(&stmts[at]))?,
        None => return None,
    };
    let Statement::Assign(declaration) = &stmts[declared] else { return None };
    let (true, [LValue::Local(r)]) = (declaration.prefix, declaration.left.as_slice()) else { return None };
    let first = nth_effective_index(stmts, i, prefix.len())?;
    let flag = flag_decl(&stmts[first]);
    let at = if flag.is_some() { nth_effective_index(stmts, first + 1, 0)? } else { first };
    if loop_body(looped).is_none() || std::mem::discriminant(&stmts[at]) != std::mem::discriminant(looped) {
        return None;
    }
    let guard = flag.as_ref().and_then(|flag| {
        nth_effective_index(stmts, at + 1, 0).filter(|&g| matches!(&stmts[g], Statement::If(branch)
            if matches!(&branch.condition, RValue::Local(read) if read == flag)
                && branch.then_block.lock().0.iter().all(is_match_trivia)
                && branch.else_block.lock().0.iter().all(is_match_trivia)))
    });
    let end = guard.unwrap_or(at) + 1;
    if (is_func_body_top && i == 0 && end == stmts.len()) || block_has_return(&stmts[i..end]) {
        return None;
    }
    let mut window = stmts[i..first].to_vec();
    window.push(match &flag {
        Some(flag) => return_from_loop(&stmts[at], flag, Some(r))?,
        None => returned_loop_exits(&stmts[at], r)?,
    });
    if !charge_window(t, &window) {
        return None;
    }
    let seed = Bindings { result: Some(r.clone()), elide: Some(own.clone()), loop_exits: true, ..Bindings::default() };
    let mut u = try_unify_seeded(t, &canon_recurse(canon_top(&window, true), true), current_func, seed)?;
    if u.result.as_ref() != Some(r) || !u.callee_locals.remove(r) || closures_capture_any(&stmts[i..end], std::slice::from_ref(r))
        || tail_has_live(last_occ, stmts, i, end, &u.callee_locals)
        || flag.is_some_and(|flag| tail_has_live(last_occ, stmts, i, end, &FxHashSet::from_iter([flag])))
    {
        return None;
    }
    Some(Hit { mode: "site_own_local", assign: k.is_none(), ..Hit::call(t, end - i, u, vec![r.clone()]) })
}

fn returned_loop_exits(looped: &Statement, r: &RcLocal) -> Option<Statement> {
    fn exits(stmts: &[Statement], r: &RcLocal, converted: &mut bool) -> Vec<Statement> {
        let mut out = Vec::with_capacity(stmts.len());
        let mut index = 0;
        while index < stmts.len() {
            match (&stmts[index], stmts.get(index + 1)) {
                (Statement::Assign(store), Some(Statement::Break(_))) if is_plain_local_write(store, r) && !store.compound => {
                    out.push(Return::new(store.right.clone()).into());
                    *converted = true;
                    index += 2;
                    continue;
                }
                (Statement::If(branch), _) => out.push(If::new(
                    branch.condition.clone(),
                    Block(exits(&branch.then_block.lock().0, r, converted)),
                    Block(exits(&branch.else_block.lock().0, r, converted)),
                ).into()),
                (statement, _) => out.push(statement.clone()),
            }
            index += 1;
        }
        out
    }
    let mut converted = false;
    let mut looped = looped.clone();
    let body = loop_body(&looped)?;
    let replaced = exits(&body.lock().0, r, &mut converted);
    if !converted {
        return None;
    }
    let block = Arc::new(Mutex::new(Block(replaced)));
    match &mut looped {
        Statement::While(node) => node.block = block,
        Statement::Repeat(node) => node.block = block,
        Statement::NumericFor(node) => node.block = block,
        Statement::GenericFor(node) => node.block = block,
        _ => unreachable!(),
    }
    Some(looped)
}

fn flag_decl(statement: &Statement) -> Option<RcLocal> {
    let Statement::Assign(assign) = statement else { return None };
    match (assign.left.as_slice(), assign.right.as_slice()) {
        ([LValue::Local(flag)], [RValue::Literal(Literal::Boolean(true))]) if assign.prefix && !assign.parallel => {
            Some(flag.clone())
        }
        _ => None,
    }
}

fn match_declared_value(
    stmts: &[Statement],
    i: usize,
    d: usize,
    t: &Target,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    current_func: Option<FnPtr>,
    site: &SitePrefix,
) -> Option<Hit> {
    let Statement::Assign(decl) = &stmts[d] else { return None };
    if !decl.prefix || decl.parallel || decl.left.len() != 1 || decl.right.len() != 1 {
        return None;
    }
    let LValue::Local(r) = &decl.left[0] else { return None };
    if is_func_body_top && i == 0 && d + 1 == stmts.len() {
        return None;
    }
    let prefix = &stmts[i..d];
    if canon_top_len_of(stmts[i..=d].iter(), true) != t.pat.len() || block_has_return(prefix) {
        return None;
    }
    let lone = i == d;
    if lone && !may_specialize(t) && unify_assignment(t, &t.ctx(), &t.pat[0], decl, false, &mut Bindings::default()).is_err() {
        return None;
    }
    let u = site.unify_store(t, Statement::Assign(Assign { prefix: false, ..decl.clone() }), current_func)?;
    let complete = u.result.as_ref() == Some(r)
        && !u.callee_locals.contains(r)
        && !block_reads_local(prefix, r)
        && !tail_has_live(last_occ, stmts, i, d + 1, &u.callee_locals);
    complete.then(|| Hit::call(t, d + 1 - i, u, vec![r.clone()]))
}

fn match_returned_local(
    stmts: &[Statement],
    i: usize,
    d: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    last_occ: &mut Liveness,
    hint: Option<&Option<RcLocal>>,
    site: &SitePrefix,
    specialized: bool,
) -> Option<Hit> {
    let prefix = &stmts[i..d];
    if t.falls_off || prefix.is_empty() || block_has_return(prefix) {
        return None;
    }
    let Some(Statement::Return(ret)) = t.pat.last() else { return None };
    if !matches!(ret.values.as_slice(), [RValue::Local(_)]) {
        return None;
    }
    let declared = prefix.iter().filter_map(|statement| match statement {
        Statement::Assign(assign) if assign.prefix => Some(assign.left.iter()),
        _ => None,
    }).flatten().filter_map(|left| left.as_local());
    let mut closure_written: Option<FxHashSet<RcLocal>> = None;
    let mut written_after: Option<FxHashSet<RcLocal>> = None;
    for local in declared {
        if hint.is_some_and(|hint| hint.as_ref() != Some(local)) {
            continue;
        }
        let in_closures = closure_written.get_or_insert_with(|| {
            let mut written = FxHashSet::default();
            closure_writes(prefix, &mut written);
            written
        });
        if in_closures.contains(local) {
            continue;
        }
        let read_later = tail_has_live(last_occ, stmts, i, d, &FxHashSet::from_iter([local.clone()]));
        if read_later
            && closures_capture_any(prefix, std::slice::from_ref(local))
            && written_after
                .get_or_insert_with(|| {
                    let mut written = FxHashSet::default();
                    collect_written(&stmts[d..], &mut written);
                    written
                })
                .contains(local)
        {
            continue;
        }
        let result = RcLocal::default();
        let store: Statement = Assign::new(vec![result.clone().into()], vec![RValue::Local(local.clone())]).into();
        let len = canon_top_len_of(prefix.iter().chain(std::iter::once(&store)), true);
        if specialized == (len == t.pat.len()) {
            continue;
        }
        let Some(u) = site.unify_store(t, store, current_func) else {
            continue;
        };
        let mut others = u.callee_locals.clone();
        others.remove(local);
        if u.result.as_ref() != Some(&result) || tail_has_live(last_occ, stmts, i, d, &others) {
            continue;
        }
        let results = if read_later { vec![local.clone()] } else { Vec::new() };
        return Some(Hit::call(t, d - i, u, results));
    }
    None
}

fn match_own_local_value(
    stmts: &[Statement],
    i: usize,
    d: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
) -> Option<Hit> {
    if narrow_prefix_only() || t.falls_off || !t.returns.is_empty() || t.prefix_len == 0 {
        return None;
    }
    let Some(Statement::If(_)) = t.pat.last() else { return None };
    let mut leaves = Vec::new();
    value_leaves(&t.pat, &mut leaves);
    let (k, own) = t.pat[..t.prefix_len].iter().enumerate().find_map(|(k, statement)| match statement {
        Statement::Assign(assign) if assign.prefix && assign.left.len() == 1 => match &assign.left[0] {
            LValue::Local(local) if leaves.iter().any(|leaf| matches!(leaf, RValue::Local(l) if l == local)) => Some((k, local.clone())),
            _ => None,
        },
        _ => None,
    })?;
    let at = nth_effective_index(stmts, i, k)?;
    let Statement::Assign(declaration) = &stmts[at] else { return None };
    let (true, [LValue::Local(r)]) = (declaration.prefix, declaration.left.as_slice()) else { return None };
    let prefix = &stmts[i..d];
    if at >= d || block_has_return(prefix) {
        return None;
    }
    let kc = t.pat.len();
    let max_w = raw_width_for_effective(stmts, d, t.pat_raw_len + 1);
    let mut site: Option<Site> = None;
    let mut ambiguous = false;
    for w in kc.saturating_sub(t.prefix_len).max(1)..=max_w {
        if is_func_body_top && i == 0 && d + w == stmts.len() {
            continue;
        }
        let region = &stmts[d..d + w];
        if canon_top_len_of(prefix.iter().chain(region), true) != kc || block_has_return(region) {
            continue;
        }
        let mut union: Vec<Statement> = Vec::with_capacity(prefix.len() + w);
        union.extend_from_slice(prefix);
        union.extend_from_slice(region);
        if !charge_window(t, &union) {
            break;
        }
        let cwin = canon_recurse(canon_top(&union, true), true);
        let seed = Bindings { result: Some(r.clone()), elide: Some(own.clone()), ..Bindings::default() };
        let Some(mut u) = try_unify_seeded(t, &cwin, current_func, seed) else { continue };
        if u.result.as_ref() != Some(r) || !u.callee_locals.remove(r) || closures_capture_any(&stmts[i..d + w], std::slice::from_ref(r)) {
            continue;
        }
        if !tail_has_live(last_occ, stmts, i, d + w, &u.callee_locals) {
            record_site(&mut site, &mut ambiguous, w, &u, None);
        }
    }
    if ambiguous {
        return None;
    }
    let site = site?;
    Some(Hit { mode: "site_own_local", ..Hit::call(t, (d - i) + site.width, site.unified, vec![r.clone()]) })
}

fn closure_writes(stmts: &[Statement], out: &mut FxHashSet<RcLocal>) {
    for statement in stmts {
        statement.traverse_rvalues_ref(&mut |value| {
            if let RValue::Closure(closure) = value {
                collect_written(&closure.function.0.lock().body.0, out);
            }
        });
        match statement {
            Statement::If(branch) => {
                closure_writes(&branch.then_block.lock().0, out);
                closure_writes(&branch.else_block.lock().0, out);
            }
            Statement::While(node) => closure_writes(&node.block.lock().0, out),
            Statement::Repeat(node) => closure_writes(&node.block.lock().0, out),
            Statement::NumericFor(node) => closure_writes(&node.block.lock().0, out),
            Statement::GenericFor(node) => closure_writes(&node.block.lock().0, out),
            _ => {}
        }
    }
}

fn match_embedded_value(
    stmts: &[Statement],
    i: usize,
    d: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    site: &SitePrefix,
) -> Option<Hit> {
    let prefix = &stmts[i..d];
    if t.falls_off || prefix.is_empty() || block_has_return(prefix) || (is_func_body_top && i == 0 && d + 1 == stmts.len())
        || crate::set_list::kept_apart(&stmts[d])
    {
        return None;
    }
    let Some(Statement::Return(ret)) = t.pat.last() else { return None };
    let [pattern_value] = ret.values.as_slice() else { return None };
    if let RValue::Local(local) = pattern_value
        && t.params.contains(local)
        && count_local_reads(&t.pat, local) == 1
    {
        return None;
    }
    let root = value_kind(pattern_value);
    let result = RcLocal::default();
    let nil_store: Statement = Assign::new(vec![result.clone().into()], vec![RValue::Literal(Literal::Nil)]).into();
    if canon_top_len_of(prefix.iter().chain(std::iter::once(&nil_store)), true) != t.pat.len() {
        return None;
    }
    let mut found = None;
    let mut replaced = 0;
    let prefix_writes = std::cell::OnceCell::new();
    let prefix_runs_code = std::cell::OnceCell::new();
    let prefix_lookup_conflict = std::cell::OnceCell::new();
    let writes = || {
        prefix_writes.get_or_init(|| {
            let mut written = FxHashSet::default();
            collect_written(prefix, &mut written);
            written
        })
    };
    let runs_code = || *prefix_runs_code.get_or_init(|| prefix_has_order_dependency(prefix, &|_| false));
    let conflicts_with_lookup = || *prefix_lookup_conflict.get_or_init(|| {
        prefix_has_order_dependency(prefix, &|local| !t.captures.uncaptured(local))
            || writes().iter().any(|local| !t.captures.uncaptured(local))
    });
    let function = current_func.map(|function| function as usize);
    let register = |local: &RcLocal| t.captures.register_of(local, function);
    let mut inert = false;
    let changed_by_prefix = |read: &Earlier| match read {
        Earlier::Value(RValue::Literal(_)) => false,
        Earlier::Value(value @ RValue::Local(local)) => {
            writes().contains(local) || (runs_code() && !t.captures.stable_at(value, function))
        }
        Earlier::Value(value) => !t.captures.constant_import(value) && conflicts_with_lookup(),
    };
    let mut offered = 0usize;
    let mut call = None;
    find_leading_value(&stmts[d], &register, &mut |value, evaluated_before, spread| {
        offered += 1;
        if value_kind(value) != root || evaluated_before.iter().any(&changed_by_prefix) {
            return false;
        }
        if let RValue::Local(local) = value
            && register(local)
            && crate::evaluation_order::region_late_read_conflict(&stmts[d..=d], local, &t.captures.may_change(local))
        {
            return false;
        }
        if spread.takes_all(value) != (spread != Spread::One && is_multiple(pattern_value)) {
            return false;
        }
        let store = Assign::new(vec![result.clone().into()], vec![value.clone()]).into();
        let Some(u) = site.unify_store(t, store, current_func) else {
            return false;
        };
        if u.result.as_ref() != Some(&result) || u.callee_locals.contains(&result) {
            return false;
        }
        let wrap = spread != Spread::One
            && !t.single_valued
            && matches!(value, RValue::Select(Select::Call(_) | Select::MethodCall(_)));
        replaced = value_nodes(value).saturating_sub(u.args.iter().map(value_nodes).sum());
        inert = evaluated_before.iter().all(|read| match read {
            Earlier::Value(RValue::Literal(_)) => true,
            Earlier::Value(value @ RValue::Local(_)) => t.captures.stable_at(value, function),
            Earlier::Value(value) => t.captures.constant_import(value),
        });
        call = Some(hosted_call(t, u.args.clone(), wrap));
        found = Some(u);
        true
    });
    let u = found?;
    let mut host = stmts[d].clone();
    let placeholder = RcLocal::default();
    visit_leading_values(&mut host, &register, &mut |value, _, _| {
        offered -= 1;
        if offered == 0 { *value = RValue::Local(placeholder.clone()); }
        offered == 0
    });
    let mut host_locals = FxHashSet::default();
    collect_reads(std::slice::from_ref(&host), &mut host_locals);
    collect_written(std::slice::from_ref(&host), &mut host_locals);
    fill_placeholder(&mut host, &placeholder, call.take().expect("the value taken"));
    if !host_locals.is_disjoint(&u.callee_locals) || tail_has_live(last_occ, stmts, i, d + 1, &u.callee_locals) {
        return None;
    }
    let mut declared = FxHashSet::default();
    collect_declared_locals(prefix, &mut declared);
    if !host_locals.is_disjoint(&declared) || tail_has_live(last_occ, stmts, i, d + 1, &declared) {
        return None;
    }
    Some(Hit { host: Some(host), partial: Some(replaced), host_inert: inert, mode: "site_embedded", ..Hit::call(t, d + 1 - i, u, Vec::new()) })
}

fn hosted_pattern(t: &Target) -> Option<RValue> {
    if t.kind != TKind::Value || t.loop_exit_at.is_some() || !t.returns.is_empty() {
        return None;
    }
    let [Statement::Return(ret)] = t.pat.as_slice() else { return None };
    let [value] = ret.values.as_slice() else { return None };
    if matches!(value, RValue::Local(local) if t.params.contains(local))
        || matches!(value, RValue::VarArg(_) | RValue::Select(Select::VarArg(_)))
    {
        return None;
    }
    (t.evidence || value_nodes(value) >= crate::expr_deinline::NODE_COUNT_FLOOR).then(|| value.clone())
}

fn statements_spread(stmts: &[Statement]) -> usize {
    stmts.iter().map(|statement| 1 + nested_blocks(statement).iter().map(|block| statements_spread(&block.lock().0)).sum::<usize>()).sum()
}

fn specialized_host(t: &Target) -> Option<&RValue> {
    if t.kind != TKind::Value || t.loop_exit_at.is_some() || !t.returns.is_empty() || !may_specialize(t) || t.specialized_floor > 1 {
        return None;
    }
    let (Statement::Return(ret), prefix) = t.pat.split_last()? else { return None };
    match ret.values.as_slice() {
        [value] if !prefix.is_empty() && !block_has_return(prefix) => Some(value),
        _ => None,
    }
}

fn select_return(pattern: &[Statement], params: &FxHashSet<RcLocal>) -> Option<(Vec<Statement>, Vec<RcLocal>)> {
    fn select(pattern: &[Statement], params: &FxHashSet<RcLocal>) -> Option<RValue> {
        let [Statement::If(branch)] = pattern else { return None };
        let arm = |block: &Block| {
            let real: Vec<Statement> = block.0.iter().filter(|s| !matches!(s, Statement::Empty(_))).cloned().collect();
            match real.as_slice() {
                [Statement::Return(ret)] if ret.values.len() == 1 => Some(ret.values[0].clone()),
                nested => select(nested, params),
            }
        };
        let (then_value, else_value) = (arm(&branch.then_block.lock())?, arm(&branch.else_block.lock())?);
        let parameter = |value: &RValue| matches!(value, RValue::Local(local) if params.contains(local));
        crate::select_value::select_value_assuming(&mut branch.condition.clone(), then_value, else_value, &parameter)
    }
    fn truthy(value: &RValue, params: &FxHashSet<RcLocal>, out: &mut Vec<RcLocal>) {
        if let RValue::Binary(or) = value
            && or.operation == BinaryOperation::Or
            && let RValue::Binary(and) = or.left.as_ref()
            && and.operation == BinaryOperation::And
            && let RValue::Local(param) = and.right.as_ref()
            && params.contains(param)
        {
            out.push(param.clone());
        }
        value.visit_rvalues(&mut |child| {
            truthy(child, params, out);
            true
        });
    }
    let (last, prefix) = pattern.split_last()?;
    if block_has_return(prefix) {
        return None;
    }
    let value = select(std::slice::from_ref(last), params)?;
    let mut needed = Vec::new();
    truthy(&value, params, &mut needed);
    Some((prefix.iter().cloned().chain([Return::new(vec![value]).into()]).collect(), needed))
}

fn value_nodes(value: &RValue) -> usize {
    match value {
        RValue::Closure(closure) => 1 + closure.function.0.lock().body.0.iter().map(dbg_stmt_node_count).sum::<usize>(),
        _ => {
            let mut nodes = 1;
            value.visit_rvalues(&mut |child| {
                nodes += value_nodes(child);
                true
            });
            nodes
        }
    }
}

fn match_hosted_value(
    stmts: &[Statement],
    i: usize,
    anchor: usize,
    t: &Target,
    canon_cache: &mut CanonCache,
    current_func: Option<FnPtr>,
) -> Option<Hit> {
    let specialized = t.hosted.is_none();
    let pattern = match &t.hosted {
        Some(pattern) => pattern,
        None => specialized_host(t)?,
    };
    let statement = stmts.get(anchor)?;
    if canon_cache.kinds(statement) & kind_bit(pattern) == 0 || crate::set_list::kept_apart(statement) {
        return None;
    }
    let kind = value_kind(pattern);
    let shaped = |value: &RValue| {
        value_kind(value) == kind && (specialized || unify_returned_value(&t.ctx(), pattern, value, &mut Bindings::default()).is_ok())
    };
    if !holds_shape(statement, &shaped) {
        return None;
    }
    let function = current_func.map(|function| function as usize);
    let register = |local: &RcLocal| t.captures.register_of(local, function);
    let unchanged = |value: &Earlier| {
        let Earlier::Value(value) = value;
        t.captures.stable_at(value, function) || t.captures.unchanged_by_calls(value)
    };
    let whole_store = |host: &Statement| match host {
        Statement::Assign(assign)
            if !assign.prefix && assign.right.len() == 1 && assign.left.iter().all(|left| matches!(left, LValue::Local(_))) =>
        {
            Some(&assign.right[0] as *const RValue)
        }
        _ => None,
    };
    let placeholder = RcLocal::default();
    let try_value = |value: &RValue, spread: Spread, whole: Option<*const RValue>| -> Option<(Unified, bool, usize)> {
        if value_kind(value) != kind || (!t.assigns && whole == Some(value as *const RValue)) {
            return None;
        }
        let elsewhere = crate::node_origins::value(value)
            .is_some_and(|origin| origin.1.known() && t.own_lines.known() && !origin.1.overlaps(t.own_lines));
        if elsewhere || !charge_unify(t, &[]) || !shaped(value) {
            return None;
        }
        let wrap = hosted_spread(t, pattern, value, spread)?;
        let result = RcLocal::default();
        let window = [Statement::Assign(Assign::new(vec![LValue::Local(result.clone())], vec![value.clone()]))];
        let u = if specialized { try_unify_specialized_site(t, &window, current_func)? } else { try_unify_site(t, &window, current_func)? };
        let argument_nodes: usize = u.args.iter().map(value_nodes).sum();
        let nodes = value_nodes(value);
        let saves = if t.evidence { nodes >= 2 + argument_nodes } else { nodes >= 1 + argument_nodes + crate::expr_deinline::NET_SAVING_FLOOR };
        let written_only = u.callee_locals.iter().all(|local| {
            u.written.iter().any(|&at| matches!(&u.args[at], RValue::Local(arg) if arg == local))
        });
        if u.result.as_ref() != Some(&result) || !written_only || !saves {
            return None;
        }
        Some((u, wrap, nodes - argument_nodes))
    };
    let mut found: Option<(Unified, bool, usize)> = None;
    let (mut place, mut by_lines) = (0, false);
    let on_lines = |value: &RValue| crate::node_origins::value(value).is_some_and(|origin| origin.1.overlaps(t.own_lines));
    let whole = whole_store(statement);
    let (mut leading, mut absorbs) = (false, false);
    let mut offered = 0usize;
    find_leading_value(statement, &register, &mut |value, evaluated_before, spread| {
        offered += 1;
        let Some(matched) = try_value(value, spread, whole) else { return false };
        place = value as *const RValue as usize;
        by_lines = on_lines(value);
        leading = true;
        absorbs = evaluated_before.iter().all(unchanged);
        found = Some(matched);
        true
    });
    if found.is_none() {
        offered = 0;
        find_value_slot(statement, &mut |value, spread| {
            offered += 1;
            found = try_value(value, spread, whole);
            place = value as *const RValue as usize;
            by_lines = on_lines(value);
            found.is_some()
        });
    }
    let (u, wrap, nodes) = found?;
    let mut host = statement.clone();
    let mut take = || {
        offered -= 1;
        offered == 0
    };
    if leading {
        visit_leading_values(&mut host, &register, &mut |value, _, _| {
            let taken = take();
            if taken { *value = RValue::Local(placeholder.clone()); }
            taken
        });
    } else {
        visit_value_slots(&mut host, &mut |value, _| {
            let taken = take();
            if taken { *value = hosted_call(t, u.args.clone(), wrap); }
            taken
        });
    }
    if leading && !absorbs {
        fill_placeholder(&mut host, &placeholder, hosted_call(t, u.args.clone(), wrap));
    }
    let placeholder = (leading && absorbs).then_some((placeholder, wrap));
    let mode = if leading { "site_hosted_leading" } else { "site_hosted" };
    Some(Hit { host: Some(host), placeholder, mode, place, by_lines, partial: Some(nodes), ..Hit::call(t, anchor + 1 - i, u, Vec::new()) })
}

fn host_returned_cell(stmts: &[Statement], i: usize, mut hit: Hit, t: &Target, current_func: Option<FnPtr>) -> Result<Hit, Hit> {
    let Some(cell) = t.returns_cell.as_ref() else { return Err(hit) };
    if hit.host.is_some() || hit.tail_ret.is_some() || !hit.results.is_empty() || hit.assign {
        return Err(hit);
    }
    let Some(at) = nth_effective_index(stmts, i + hit.consume, 0) else { return Err(hit) };
    let function = current_func.map(|function| function as usize);
    if t.captures.register_of(cell, function)
        && crate::evaluation_order::region_late_read_conflict(&stmts[at..=at], cell, &t.captures.may_change(cell))
    {
        return Err(hit);
    }
    let register = |local: &RcLocal| t.captures.register_of(local, function);
    let unchanged = |value: &Earlier| {
        let Earlier::Value(value) = value;
        t.captures.stable_at(value, function) || t.captures.unchanged_by_calls(value)
    };
    let placeholder = RcLocal::default();
    let mut host = stmts[at].clone();
    let mut taken: Option<bool> = None;
    visit_leading_values(&mut host, &register, &mut |value, evaluated_before, spread| {
        if !matches!(value, RValue::Local(read) if read == cell) {
            return false;
        }
        if spread == Spread::One || t.single_valued {
            taken = Some(evaluated_before.iter().all(unchanged));
            *value = RValue::Local(placeholder.clone());
        }
        true
    });
    if taken != Some(true) {
        return Err(hit);
    }
    hit.placeholder = Some((placeholder, false));
    hit.consume = at + 1 - i;
    hit.host = Some(host);
    hit.partial = Some(1);
    hit.mode = "site_returned_cell";
    Ok(hit)
}

fn holds_shape(statement: &Statement, shaped: &dyn Fn(&RValue) -> bool) -> bool {
    fn walk(value: &RValue, shaped: &dyn Fn(&RValue) -> bool) -> bool {
        shaped(value) || !value.visit_rvalues(&mut |child| !walk(child, shaped))
    }
    match statement {
        Statement::Assign(_)
        | Statement::Call(_)
        | Statement::MethodCall(_)
        | Statement::Return(_)
        | Statement::If(_)
        | Statement::While(_)
        | Statement::NumericFor(_)
        | Statement::GenericFor(_) => !visit_stmt_rvalues(statement, &mut |value| !walk(value, shaped)),
        _ => false,
    }
}

fn hosted_spread(t: &Target, pattern: &RValue, site: &RValue, spread: Spread) -> Option<bool> {
    match (is_multiple(pattern), site) {
        (true, RValue::Call(_) | RValue::MethodCall(_)) => (spread != Spread::Values).then_some(false),
        (true, RValue::Select(Select::Call(_) | Select::MethodCall(_))) => Some(spread != Spread::One),
        (true, _) => None,
        (false, RValue::Call(_) | RValue::MethodCall(_)) if matches!(pattern, RValue::Select(_)) => {
            (spread == Spread::One).then_some(false)
        }
        (false, _) => (spread == Spread::One || t.single_valued).then_some(false),
    }
}

fn hosted_call(t: &Target, mut args: Vec<RValue>, wrap: bool) -> RValue {
    fill_left_out(&mut args, t.read_arity());
    let mut call = Call::new(RValue::Local(t.f_local.clone()), args).reconstructed(crate::call_origins::Kind::StatementDeinline);
    call.one_result = t.single_valued;
    if wrap { RValue::Select(Select::Call(call)) } else { RValue::Call(call) }
}

fn select_prefix_calls(statement: &mut Statement) {
    fn selected(prefix: &mut RValue) {
        if matches!(prefix, RValue::Call(call) if call.rebuilt.is_some()) {
            let RValue::Call(call) = std::mem::replace(prefix, RValue::Literal(Literal::Nil)) else { unreachable!() };
            *prefix = RValue::Select(Select::Call(call));
        }
    }
    fn walk(value: &mut RValue) {
        match value {
            RValue::Index(index) => selected(&mut index.left),
            RValue::Call(call) | RValue::Select(Select::Call(call)) => selected(&mut call.value),
            RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => selected(&mut call.value),
            _ => {}
        }
        value.visit_rvalues_mut(&mut |child| {
            walk(child);
            true
        });
    }
    match statement {
        Statement::Call(call) => selected(&mut call.value),
        Statement::MethodCall(call) => selected(&mut call.value),
        Statement::Assign(assign) => {
            for left in &mut assign.left {
                if let LValue::Index(index) = left {
                    selected(&mut index.left);
                }
            }
        }
        _ => {}
    }
    visit_stmt_rvalues_mut(statement, &mut |value| {
        walk(value);
        true
    });
}

fn fill_placeholder(statement: &mut Statement, placeholder: &RcLocal, value: RValue) {
    fn fill(slot: &mut RValue, placeholder: &RcLocal, value: &mut Option<RValue>) -> bool {
        if matches!(slot, RValue::Local(local) if local == placeholder) {
            *slot = value.take().expect("one placeholder");
            return true;
        }
        let mut done = false;
        slot.visit_rvalues_mut(&mut |child| {
            done = fill(child, placeholder, value);
            !done
        });
        done
    }
    let mut value = Some(value);
    visit_stmt_rvalues_mut(statement, &mut |slot| !fill(slot, placeholder, &mut value));
    debug_assert!(value.is_none(), "the placeholder was filled");
}

macro_rules! value_walks {
    ($slots:ident, $leading:ident, $children:ident, $iter:ident, $as:ident $(, $mut:tt)?) => {
    fn $slots(statement: &$($mut)? Statement, visit: &mut impl FnMut(&$($mut)? RValue, Spread) -> bool) -> bool {
        fn value(slot: &$($mut)? RValue, spread: Spread, visit: &mut impl FnMut(&$($mut)? RValue, Spread) -> bool) -> bool {
            if visit(slot, spread) {
                return true;
            }
            match slot {
                RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                    value(&$($mut)? call.value, Spread::One, visit) || list(&$($mut)? call.arguments, Spread::Values, visit)
                }
                RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
                    value(&$($mut)? call.value, Spread::One, visit) || list(&$($mut)? call.arguments, Spread::Values, visit)
                }
                RValue::Table(table) => {
                    let last = table.0.len();
                    table.0.$iter().enumerate().any(|(at, (key, item))| {
                        let spread = if key.is_none() && at + 1 == last { Spread::Values } else { Spread::One };
                        key.$as().is_some_and(|key| value(key, Spread::One, visit)) || value(item, spread, visit)
                    })
                }
                RValue::Closure(_) => false,
                other => {
                    let mut taken = false;
                    other.$children(&mut |child| {
                        taken = value(child, Spread::One, visit);
                        !taken
                    });
                    taken
                }
            }
        }
        fn list(values: &$($mut)? [RValue], last: Spread, visit: &mut impl FnMut(&$($mut)? RValue, Spread) -> bool) -> bool {
            let count = values.len();
            values.$iter().enumerate().any(|(at, slot)| value(slot, if at + 1 == count { last } else { Spread::One }, visit))
        }
        match statement {
            Statement::Assign(assign) if !assign.parallel => {
                let last = if assign.left.len() > assign.right.len() { Spread::Store } else { Spread::One };
                assign.left.$iter().any(|left| match left {
                    LValue::Index(index) => value(&$($mut)? index.left, Spread::One, visit) || value(&$($mut)? index.right, Spread::One, visit),
                    _ => false,
                }) || list(&$($mut)? assign.right, last, visit)
            }
            Statement::Call(call) => value(&$($mut)? call.value, Spread::One, visit) || list(&$($mut)? call.arguments, Spread::Values, visit),
            Statement::MethodCall(call) => {
                value(&$($mut)? call.value, Spread::One, visit) || list(&$($mut)? call.arguments, Spread::Values, visit)
            }
            Statement::Return(ret) => list(&$($mut)? ret.values, Spread::Values, visit),
            Statement::If(branch) => value(&$($mut)? branch.condition, Spread::One, visit),
            Statement::While(node) => value(&$($mut)? node.condition, Spread::One, visit),
            Statement::NumericFor(node) => {
                value(&$($mut)? node.initial, Spread::One, visit)
                    || value(&$($mut)? node.limit, Spread::One, visit)
                    || value(&$($mut)? node.step, Spread::One, visit)
            }
            Statement::GenericFor(node) => list(&$($mut)? node.right, Spread::Store, visit),
            Statement::SetList(node) => {
                let last = if node.tail.is_none() { Spread::Values } else { Spread::One };
                list(&$($mut)? node.values, last, visit)
                    || node.tail.$as().is_some_and(|tail| value(tail, Spread::Values, visit))
            }
            _ => false,
        }
    }

    fn $leading(
        statement: &$($mut)? Statement,
        register: &dyn Fn(&RcLocal) -> bool,
        visit: &mut impl FnMut(&$($mut)? RValue, &[Earlier], Spread) -> bool,
    ) -> bool {
        #[derive(PartialEq)]
        enum Flow {
            Taken,
            Clear,
            Blocked,
        }
        fn walk(
            value: &$($mut)? RValue,
            spread: Spread,
            visit: &mut impl FnMut(&$($mut)? RValue, &[Earlier], Spread) -> bool,
            before: &mut Vec<Earlier>,
        ) -> Flow {
            if visit(value, before, spread) {
                return Flow::Taken;
            }
            match value {
                RValue::Literal(_) | RValue::Local(_) | RValue::Global(_) => {
                    before.push(Earlier::Value(value.clone()));
                    Flow::Clear
                }
                RValue::Index(index) if is_import_path(&index.left) && matches!(*index.right, RValue::Literal(_)) => {
                    before.push(Earlier::Value(value.clone()));
                    Flow::Clear
                }
                RValue::Binary(binary) if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) => {
                    match walk(&$($mut)? binary.left, Spread::One, visit, before) {
                        Flow::Taken => Flow::Taken,
                        _ => Flow::Blocked,
                    }
                }
                RValue::IfExpression(select) => match walk(&$($mut)? select.condition, Spread::One, visit, before) {
                    Flow::Taken => Flow::Taken,
                    _ => Flow::Blocked,
                },
                RValue::Unary(unary) if unary.operation == UnaryOperation::Not => walk(&$($mut)? unary.value, Spread::One, visit, before),
                RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => {
                    match walk_method(&$($mut)? call.value, &$($mut)? call.arguments, visit, before) {
                        Flow::Taken => Flow::Taken,
                        _ => Flow::Blocked,
                    }
                }
                RValue::Call(call) | RValue::Select(Select::Call(call)) => {
                    match walk_call(&$($mut)? call.value, &$($mut)? call.arguments, visit, before) {
                        Flow::Taken => Flow::Taken,
                        _ => Flow::Blocked,
                    }
                }
                RValue::Select(_) | RValue::Index(_) | RValue::Binary(_) | RValue::Unary(_) => {
                    let mut flow = Flow::Clear;
                    value.$children(&mut |child| {
                        flow = walk(child, Spread::One, visit, before);
                        flow == Flow::Clear
                    });
                    if flow == Flow::Taken { Flow::Taken } else { Flow::Blocked }
                }
                _ => Flow::Blocked,
            }
        }
        fn walk_all<'a>(
            values: impl IntoIterator<Item = &'a $($mut)? RValue>,
            last: Spread,
            visit: &mut impl FnMut(&$($mut)? RValue, &[Earlier], Spread) -> bool,
            before: &mut Vec<Earlier>,
        ) -> Flow {
            let mut values = values.into_iter().peekable();
            while let Some(value) = values.next() {
                let spread = if values.peek().is_none() { last } else { Spread::One };
                match walk(value, spread, visit, before) {
                    Flow::Clear => {}
                    flow => return flow,
                }
            }
            Flow::Clear
        }
        fn walk_call(
            callee: &$($mut)? RValue,
            arguments: &$($mut)? [RValue],
            visit: &mut impl FnMut(&$($mut)? RValue, &[Earlier], Spread) -> bool,
            before: &mut Vec<Earlier>,
        ) -> Flow {
            match walk(callee, Spread::One, visit, before) {
                Flow::Clear => walk_all(arguments, Spread::Values, visit, before),
                flow => flow,
            }
        }
        fn walk_method(
            receiver: &$($mut)? RValue,
            arguments: &$($mut)? [RValue],
            visit: &mut impl FnMut(&$($mut)? RValue, &[Earlier], Spread) -> bool,
            before: &mut Vec<Earlier>,
        ) -> Flow {
            walk_call(receiver, arguments, visit, before)
        }
        let mut before = Vec::new();
        let flow = match statement {
            Statement::Assign(assign) if !assign.parallel => {
                let last = if assign.left.len() > assign.right.len() { Spread::Store } else { Spread::One };
                let mut addresses = Vec::new();
                for lhs in &$($mut)? assign.left {
                    if let LValue::Index(index) = lhs {
                        for address in [&$($mut)? *index.left, &$($mut)? *index.right] {
                            if !matches!(address, RValue::Local(local) if register(local)) {
                                addresses.push(address);
                            }
                        }
                    }
                }
                match walk_all(addresses, Spread::One, visit, &mut before) {
                    Flow::Clear => walk_all(&$($mut)? assign.right, last, visit, &mut before),
                    flow => flow,
                }
            }
            Statement::Call(call) => walk_call(&$($mut)? call.value, &$($mut)? call.arguments, visit, &mut before),
            Statement::MethodCall(call) => walk_method(&$($mut)? call.value, &$($mut)? call.arguments, visit, &mut before),
            Statement::Return(ret) => walk_all(&$($mut)? ret.values, Spread::Values, visit, &mut before),
            Statement::If(branch) => walk(&$($mut)? branch.condition, Spread::One, visit, &mut before),
            Statement::SetList(node) => {
                let last = if node.tail.is_none() { Spread::Values } else { Spread::One };
                match (walk_all(&$($mut)? node.values, last, visit, &mut before), node.tail.$as()) {
                    (Flow::Clear, Some(tail)) => walk(tail, Spread::Values, visit, &mut before),
                    (flow, _) => flow,
                }
            }
            _ => Flow::Blocked,
        };
        flow == Flow::Taken
    }
    };
}

value_walks!(visit_value_slots, visit_leading_values, visit_rvalues_mut, iter_mut, as_mut, mut);
value_walks!(find_value_slot, find_leading_value, visit_rvalues, iter, as_ref);

#[derive(PartialEq)]
enum ValueKind {
    Call,
    MethodCall,
    Other(std::mem::Discriminant<RValue>),
}

fn value_kind(value: &RValue) -> ValueKind {
    match value {
        RValue::Call(_) | RValue::Select(Select::Call(_)) => ValueKind::Call,
        RValue::MethodCall(_) | RValue::Select(Select::MethodCall(_)) => ValueKind::MethodCall,
        _ => ValueKind::Other(std::mem::discriminant(value)),
    }
}

fn kind_bit(value: &RValue) -> u32 {
    1 << match value {
        RValue::Call(_) | RValue::Select(Select::Call(_)) => 0,
        RValue::MethodCall(_) | RValue::Select(Select::MethodCall(_)) => 1,
        RValue::Binary(_) => 2,
        RValue::Unary(_) => 3,
        RValue::Index(_) => 4,
        RValue::Table(_) => 5,
        RValue::Closure(_) => 6,
        RValue::Local(_) => 7,
        RValue::Literal(_) => 8,
        RValue::Global(_) => 9,
        RValue::IfExpression(_) => 10,
        _ => 11,
    }
}

fn is_multiple(value: &RValue) -> bool {
    matches!(value, RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_))
}

fn fill_left_out(args: &mut Vec<RValue>, read_arity: usize) {
    if args.len() < read_arity && args.last().is_some_and(is_multiple) {
        args.resize(read_arity, RValue::Literal(Literal::Nil));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Spread {
    One,
    Values,
    Store,
}

impl Spread {
    fn takes_all(self, value: &RValue) -> bool {
        match self {
            Spread::One => false,
            Spread::Values => is_multiple(value),
            Spread::Store => is_multiple(value) || matches!(value, RValue::Select(Select::Call(_) | Select::MethodCall(_) | Select::VarArg(_))),
        }
    }
}

enum Earlier {
    Value(RValue),
}

fn prefix_has_order_dependency(stmts: &[Statement], capture: &impl Fn(&RcLocal) -> bool) -> bool {
    stmts.iter().any(|statement| match statement {
        Statement::Assign(assign) => {
            assign.left.iter().any(|left| !matches!(left, LValue::Local(_)))
                || assign.right.iter().any(|value| {
                    crate::effects::summarize(value, capture).effects.has_order_dependency()
                })
        }
        Statement::Comment(_) | Statement::Empty(_) => false,
        _ => true,
    })
}

fn is_import_path(value: &RValue) -> bool {
    match value {
        RValue::Global(_) => true,
        RValue::Index(index) => matches!(*index.right, RValue::Literal(Literal::String(_))) && is_import_path(&index.left),
        _ => false,
    }
}

/// analysis (arg hoist-safety + region writes inside `try_unify_site`, the RESULT
fn match_value_prefixed(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
    reach: usize,
) -> Option<Hit> {
    match_value_prefixed_plain(stmts, i, t, current_func, is_func_body_top, last_occ)
        .or_else(|| match_returned_local_specialized(stmts, i, t, current_func, last_occ, reach))
}

fn match_returned_local_specialized(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    last_occ: &mut Liveness,
    reach: usize,
) -> Option<Hit> {
    if !may_specialize(t) || !matches!(t.pat.last(), Some(Statement::Return(ret)) if matches!(ret.values.as_slice(), [RValue::Local(_)])) {
        return None;
    }
    if !may_open_specialized_copy(t, &t.pat, &stmts[i], 0) {
        return None;
    }
    fn spread(stmts: &[Statement]) -> usize {
        stmts.iter().map(|statement| 1 + nested_blocks(statement).iter().map(|block| spread(&block.lock().0)).sum::<usize>()).sum()
    }
    let mut found = None;
    for k in (1..spread(&t.pat)).filter(|&k| k != t.prefix_len) {
        let Some(d) = nth_effective_index(stmts, i, k).filter(|&d| d <= reach) else { break };
        if result_decl(&stmts[d]).is_some() {
            continue;
        }
        let hit = match_returned_local(stmts, i, d, t, current_func, last_occ, None, &SitePrefix::new(&stmts[i..d]), true)
            .filter(|hit| !hit.inferred.as_ref().is_some_and(|param| continues_pruned_branch(t, param, stmts, i + hit.consume)));
        if hit.is_some() {
            if found.is_some() {
                return None;
            }
            found = hit;
        }
    }
    found
}

fn match_value_prefixed_plain(
    stmts: &[Statement],
    i: usize,
    t: &Target,
    current_func: Option<FnPtr>,
    is_func_body_top: bool,
    last_occ: &mut Liveness,
) -> Option<Hit> {
    if head_refused(t, &stmts[i..])
        || (!may_specialize(t) && (leading_condition_refused(t, &stmts[i..]) || leading_prefix_refused(t, &stmts[i..])))
    {
        return None;
    }
    let p = t.prefix_len;
    let d = nth_effective_index(stmts, i, p)?;
    let Some(r) = result_decl(&stmts[d]) else {
        let Some(site) = prefix_may_unify(t, &stmts[i..d]) else {
            return match_own_local_value(stmts, i, d, t, current_func, is_func_body_top, last_occ);
        };
        let returned_hint = site.bindings.as_ref().and_then(|bindings| {
            let Some(Statement::Return(ret)) = t.pat.last() else { return None };
            let [RValue::Local(local)] = ret.values.as_slice() else { return None };
            Some(bindings.locals.get(local).cloned())
        });
        return match_declared_value(stmts, i, d, t, is_func_body_top, last_occ, current_func, &site)
            .or_else(|| match_embedded_value(stmts, i, d, t, current_func, is_func_body_top, last_occ, &site))
            .or_else(|| match_returned_local(stmts, i, d, t, current_func, last_occ, returned_hint.as_ref(), &site, false))
            .or_else(|| match_own_local_value(stmts, i, d, t, current_func, is_func_body_top, last_occ));
    };
    let kc = t.pat.len();
    let region_start = d + 1;
    let max_w = raw_width_for_effective(stmts, region_start, t.pat_raw_len + 1);
    let prefix = &stmts[i..d];
    if block_has_return(prefix) {
        return None;
    }
    let mut site: Option<Site> = None;
    let mut ambiguous = false;
    for w in kc.saturating_sub(p)..=max_w {
        if w == 0 {
            continue;
        }
        if is_func_body_top && i == 0 && region_start + w == stmts.len() {
            continue;
        }
        let region = &stmts[region_start..region_start + w];
        if canon_top_len_of(prefix.iter().chain(region), true) != kc {
            continue;
        }
        if block_has_return(region) {
            continue;
        }
        let aliased = alias_result_leaves(region, &r, t.captures.uncaptured(&r))
            .filter(|rewritten| !block_has_return(rewritten) && canon_top_len_of(prefix.iter().chain(rewritten.iter()), true) == kc);
        let mut stop = false;
        for region in std::iter::once(region).chain(aliased.as_deref()) {
            let mut union: Vec<Statement> = Vec::with_capacity(p + region.len());
            union.extend_from_slice(prefix);
            union.extend_from_slice(region);
            if !charge_window(t, &union) {
                stop = true;
                break;
            }
            let cwin = {
                dprof::inc(&dprof::CANON_RECURSE_CALLS, 1);
                crate::telemetry::count("canonicalize_calls", 1);
                let _t = dprof::T::new(&dprof::CANON_RECURSE_US);
                canon_recurse(canon_top(&union, true), true)
            };
            if let Some(u) = try_unify_declared_result(t, &cwin, current_func) {
                if u.result.as_ref() == Some(&r)
                    && !u.callee_locals.contains(&r)
                    && !block_reads_local(prefix, &r)
                    && !block_reads_local(region, &r)
                    && !tail_has_live(last_occ, stmts, i, region_start + w, &u.callee_locals)
                {
                    record_site(&mut site, &mut ambiguous, w, &u, None);
                    break;
                }
            }
        }
        if stop {
            break;
        }
    }
    if ambiguous {
        return None;
    }
    let site = site?;
    Some(Hit::call(t, (d - i) + 1 + site.width, site.unified, vec![r]))
}

fn prefix_may_unify<'a>(t: &Target, prefix: &'a [Statement]) -> Option<SitePrefix<'a>> {
    let site = SitePrefix::new(prefix);
    if narrow_prefix(&t.pat) || may_specialize(t) || block_has_return(prefix) {
        return Some(site);
    }
    if !charge_window(t, prefix) {
        return None;
    }
    let mut bindings = Bindings::default();
    let unified = {
        let window = site.window();
        unify_block(t, &t.pat[..t.prefix_len], &window[..window.len() - 1], &mut bindings).is_ok()
    };
    unified.then(|| SitePrefix { bindings: Some(bindings), ..site })
}

struct SitePrefix<'a> {
    statements: &'a [Statement],
    window: std::cell::RefCell<Option<Vec<Statement>>>,
    nodes: std::cell::Cell<Option<usize>>,
    bindings: Option<Bindings>,
}

impl<'a> SitePrefix<'a> {
    fn new(statements: &'a [Statement]) -> Self {
        Self { statements, window: Default::default(), nodes: Default::default(), bindings: None }
    }

    fn window(&self) -> std::cell::RefMut<'_, Vec<Statement>> {
        std::cell::RefMut::map(self.window.borrow_mut(), |window| {
            window.get_or_insert_with(|| {
                let mut window = canon_recurse(canon_top(self.statements, true), true);
                window.push(Statement::Empty(crate::Empty {}));
                window
            })
        })
    }

    fn unify_store(&self, t: &Target, store: Statement, current_func: Option<FnPtr>) -> Option<Unified> {
        if let Some(bindings) = &self.bindings {
            if !charge_unify(t, &[]) {
                return None;
            }
            let mut b = bindings.clone();
            unify_stmt(t, t.pat.last()?, &store, &mut b).ok()?;
            let mut window = self.window();
            *window.last_mut()? = store;
            return finish_unified(t, &window, b, current_func);
        }
        let nodes = self.nodes.get().unwrap_or_else(|| {
            let nodes = self.statements.iter().map(dbg_stmt_node_count).sum();
            self.nodes.set(Some(nodes));
            nodes
        });
        if t.search.exhausted() || !t.search.spend(nodes + dbg_stmt_node_count(&store)) {
            return None;
        }
        let mut window = self.window();
        *window.last_mut()? = store;
        try_unify_site_any(t, &window, current_func)
    }
}

fn alias_result_leaves(region: &[Statement], r: &RcLocal, allow_merged: bool) -> Option<Vec<Statement>> {
    let mut out = region.to_vec();
    let mut changed = false;
    alias_leaf_block(&mut out, r, allow_merged, &mut changed);
    changed.then_some(out)
}

fn is_plain_local_write(a: &Assign, r: &RcLocal) -> bool {
    !a.prefix
        && !a.parallel
        && !a.compound
        && a.left.len() == 1
        && a.right.len() == 1
        && matches!(&a.left[0], LValue::Local(x) if x == r)
}

fn alias_leaf_block(stmts: &mut Vec<Statement>, r: &RcLocal, allow_merged: bool, changed: &mut bool) {
    let Some(last) = stmts.iter().rposition(|s| !is_match_trivia(s)) else {
        return;
    };
    if let Statement::If(f) = &stmts[last] {
        let mut then = f.then_block.lock().0.clone();
        let mut els = f.else_block.lock().0.clone();
        let mut w: FxHashSet<RcLocal> = FxHashSet::default();
        collect_written(&then, &mut w);
        collect_written(&els, &mut w);
        if w.contains(r) {
            let cond = f.condition.clone();
            alias_leaf_block(&mut then, r, allow_merged, changed);
            alias_leaf_block(&mut els, r, allow_merged, changed);
            stmts[last] = Statement::If(If::new(cond, Block(then), Block(els)));
            if allow_merged && alias_merged_result(stmts, last, r) {
                *changed = true;
            }
            return;
        }
    }
    if matches!(&stmts[last], Statement::Assign(a) if is_plain_local_write(a, r))
        || matches!(
            &stmts[last],
            Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
        )
    {
        return;
    }
    let writes: Vec<usize> = stmts
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(s, Statement::Assign(a) if is_plain_local_write(a, r)))
        .map(|(j, _)| j)
        .collect();
    if writes.len() != 1 {
        return;
    }
    let m = writes[0];
    for (j, s) in stmts.iter().enumerate() {
        if j == m {
            continue;
        }
        let mut w: FxHashSet<RcLocal> = FxHashSet::default();
        collect_written(std::slice::from_ref(s), &mut w);
        if w.contains(r) {
            return;
        }
    }
    if block_reads_local(&stmts[..m], r)
        || has_depth_zero_loop_control(&stmts[m + 1..], 0)
        || stmts[m + 1..]
            .iter()
            .any(|s| !visit_stmt_rvalues(s, &mut |rv| !local_queries::closure_reads(rv, r)))
    {
        return;
    }
    let t = RcLocal::default();
    let Statement::Assign(a) = &mut stmts[m] else {
        unreachable!()
    };
    a.left[0] = LValue::Local(t.clone());
    a.prefix = true;
    for s in stmts.drain(m + 1..).collect::<Vec<_>>() {
        let s = subst_reads_owned(s, r, &t);
        stmts.push(s);
    }
    stmts.push(Statement::Assign(Assign {
        node_origin: Default::default(),
        left: vec![LValue::Local(r.clone())],
        right: vec![RValue::Local(t)],
        prefix: false,
        parallel: false,
        compound: false,
    }));
    *changed = true;
}

fn alias_merged_result(stmts: &mut [Statement], last: usize, r: &RcLocal) -> bool {
    let Some(first) = stmts[..last].iter().position(|statement| {
        matches!(statement, Statement::Assign(assign) if is_plain_local_write(assign, r))
    }) else {
        return false;
    };
    if block_reads_local(&stmts[..=first], r)
        || block_writes_local(&stmts[..first], r)
        || !result_writes_are_terminal(&stmts[first + 1..=last], r)
        || has_depth_zero_loop_control(&stmts[first + 1..=last], 0)
        || closures_capture_any(&stmts[first..=last], std::slice::from_ref(r))
    {
        return false;
    }

    let temp = RcLocal::default();
    let Statement::Assign(assign) = &mut stmts[first] else { unreachable!() };
    assign.left[0] = LValue::Local(temp.clone());
    assign.prefix = true;
    for statement in &mut stmts[first + 1..=last] {
        *statement = subst_reads_owned(statement.clone(), r, &temp);
    }
    let Statement::If(branch) = &mut stmts[last] else { unreachable!() };
    complete_result_leaves(&mut branch.then_block.lock().0, r, &temp);
    complete_result_leaves(&mut branch.else_block.lock().0, r, &temp);
    true
}

fn complete_result_leaves(stmts: &mut Vec<Statement>, result: &RcLocal, original: &RcLocal) {
    match stmts.iter_mut().rfind(|statement| !is_match_trivia(statement)) {
        Some(Statement::Assign(assign)) if is_plain_local_write(assign, result) => return,
        Some(Statement::If(branch)) => {
            complete_result_leaves(&mut branch.then_block.lock().0, result, original);
            complete_result_leaves(&mut branch.else_block.lock().0, result, original);
            return;
        }
        _ => {}
    }
    stmts.push(Assign::new(vec![result.clone().into()], vec![original.clone().into()]).into());
}

fn subst_reads_owned(s: Statement, old: &RcLocal, new: &RcLocal) -> Statement {
    let sub_block = |b: &Arc<Mutex<Block>>| -> Block {
        Block(
            b.lock()
                .0
                .iter()
                .cloned()
                .map(|st| subst_reads_owned(st, old, new))
                .collect(),
        )
    };
    match s {
        Statement::If(mut f) => {
            f.condition.replace_values_read(old, new);
            let then = sub_block(&f.then_block);
            let els = sub_block(&f.else_block);
            Statement::If(If::new(f.condition, then, els))
        }
        Statement::While(mut w) => {
            w.condition.replace_values_read(old, new);
            let block = sub_block(&w.block);
            Statement::While(While::new(w.condition, block))
        }
        Statement::Repeat(mut rp) => {
            rp.condition.replace_values_read(old, new);
            let block = sub_block(&rp.block);
            Statement::Repeat(Repeat::new(rp.condition, block))
        }
        Statement::NumericFor(mut nf) => {
            nf.initial.replace_values_read(old, new);
            nf.limit.replace_values_read(old, new);
            nf.step.replace_values_read(old, new);
            let block = sub_block(&nf.block);
            Statement::NumericFor(Box::new(NumericFor {
                block: Arc::new(Mutex::new(block)),
                initial: nf.initial,
                limit: nf.limit,
                step: nf.step,
                counter: nf.counter,
            }))
        }
        Statement::GenericFor(mut gf) => {
            for rv in &mut gf.right {
                rv.replace_values_read(old, new);
            }
            let block = sub_block(&gf.block);
            Statement::GenericFor(GenericFor {
                res_locals: gf.res_locals,
                right: gf.right,
                block: Arc::new(Mutex::new(block)),
                origin: gf.origin,
            })
        }
        mut other => {
            other.replace_values_read(old, new);
            other
        }
    }
}

#[derive(Clone)]
struct Unified {
    args: Vec<RValue>,
    result: Option<RcLocal>,
    callee_locals: FxHashSet<RcLocal>,
    returned: Vec<RcLocal>,
    inferred: Option<RcLocal>,
    written: Vec<usize>,
    first_moved: Option<usize>,
}

fn try_unify_site(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    try_unify_seeded(t, cwin, current_func, Bindings::default())
}

fn try_unify_seeded(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>, mut b: Bindings) -> Option<Unified> {
    dprof::inc(&dprof::UNIFY_CALLS, 1);
    crate::telemetry::count("unify_calls", 1);
    let _t = dprof::T::new(&dprof::UNIFY_US);
    if unify_block(t, &t.pat, cwin, &mut b).is_err() {
        return None;
    }
    finish_unified(t, cwin, b, current_func)
}

fn refused<T>(reason: &'static str) -> Option<T> {
    crate::reconstruction_stats::refuse_site(reason);
    None
}

fn finish_unified(t: &Target, cwin: &[Statement], b: Bindings, current_func: Option<FnPtr>) -> Option<Unified> {
    finish_unified_reading(t, cwin, b, current_func, t.leading())
}

fn finish_unified_reading(
    t: &Target,
    cwin: &[Statement],
    mut b: Bindings,
    current_func: Option<FnPtr>,
    leading: &crate::evaluation_order::LeadingReads,
) -> Option<Unified> {
    if !t.captures.copies_agree_at(t.func_ptr as usize, current_func.map(|function| function as usize)) {
        return refused("copy_capture_changed");
    }
    if let Err(reason) = resolve_equations(t, &mut b, current_func) {
        return reason.and_then(refused);
    }
    if (b.folded || !b.truths.is_empty())
        && t.fold.is_none()
        && t.lines.as_ref().is_none_or(|lines| lines.copies_at_any_depth(current_func, t.proto) == 0)
    {
        return refused("constant_outside_copies");
    }
    for param in &b.truths {
        if b.params.get(param).is_some_and(|value| matches!(value, RValue::Literal(Literal::Nil | Literal::Boolean(false)))) {
            b.params.insert(param.clone(), RValue::Literal(falsy_argument(t, param)));
        }
    }
    if let Some((param, truth)) = &t.inferred {
        if b.params.contains_key(param) {
            return refused("constant_parameter_still_read");
        }
        b.params.insert(param.clone(), RValue::Literal(truth.literal()));
    }
    let mut args = Vec::with_capacity(t.param_order.len());
    let mut written = Vec::new();
    for (idx, p) in t.param_order.iter().enumerate() {
        if t.written_params.contains(p) {
            let Some(local) = b.locals.get(p) else {
                return refused("written_parameter_unbound");
            };
            written.push(idx);
            args.push(RValue::Local(local.clone()));
            continue;
        }
        match b.params.get(p) {
            Some(e) => args.push(e.clone()),
            None if t.unread.contains(p) => args.push(RValue::Literal(Literal::Nil)),
            None => return refused("parameter_unbound"),
        }
    }
    while args
        .last()
        .is_some_and(|a| matches!(a, RValue::Literal(Literal::Nil)))
        && (t.unread.contains(&t.param_order[args.len() - 1])
            || b.truths.contains(&t.param_order[args.len() - 1])
            || matches!(&t.inferred, Some((param, InferredTruth::Omitted)) if *param == t.param_order[args.len() - 1]))
    {
        args.pop();
    }
    // Argument hoist-safety. Turning the region back into `f(args)` evaluates
    if t.free_cells().iter().any(|local| {
        t.captures.register_of(local, current_func.map(|function| function as usize))
            && crate::evaluation_order::region_late_read_conflict(cwin, local, &t.captures.may_change(local))
    }) {
        return refused("late_read_conflict");
    }
    let mut region_writes: FxHashSet<RcLocal> = FxHashSet::default();
    collect_written(cwin, &mut region_writes);
    if b.assigned && let Some(result) = &b.result {
        if !result_writes_are_terminal(cwin, result) {
            return refused("result_written_before_its_leaf");
        }
        let read = block_reads_local(cwin, result) || args.iter().any(|a| reads_local(a, result));
        if read && t.captures.closure_written(result) {
            return refused("result_written_by_closure");
        }
        if args.iter().any(|a| reads_local(a, result)) && closures_capture_any(cwin, std::slice::from_ref(result)) {
            return refused("result_captured_in_region");
        }
        region_writes.remove(result);
    }
    let mut unstable: Vec<(&RcLocal, bool)> = Vec::new();
    let mut first_moved = None;
    for (idx, a) in args.iter().enumerate() {
        if written.contains(&idx) {
            continue;
        }
        let register = |value: &RValue| t.captures.stable_at(value, current_func.map(|function| function as usize));
        let stable = |value: &RValue| match value {
            RValue::Closure(closure) => closure.upvalues.iter().all(|upvalue| match upvalue {
                Upvalue::Copy(local) => register(&RValue::Local(local.clone())),
                Upvalue::Ref(_) => true,
            }),
            value => register(value),
        };
        if is_identity_producing(a)
            && (reads_in_loop(&t.pat, &t.param_order[idx])
                || closures_capture_any(&[Return::new(vec![a.clone()]).into()], &b.locals.values().cloned().collect::<Vec<_>>()))
        {
            return refused("argument_made_in_region");
        }
        if !stable(a) && !(matches!(a, RValue::Table(_)) && stable_table(a, names_parameter(&t.pat, &t.param_order[idx]), &stable)) {
            unstable.push((&t.param_order[idx], matches!(a, RValue::Local(_))));
            first_moved.get_or_insert(idx);
        }
        if reads_on_evaluation(a).iter().any(|read| region_writes.contains(*read)) {
            return refused("argument_reads_region_write");
        }
    }
    if !leading.admits(unstable.iter().copied()) {
        let constants: FxHashMap<RcLocal, RValue> =
            b.params.iter().filter(|(_, value)| matches!(value, RValue::Literal(_))).map(|(p, v)| (p.clone(), v.clone())).collect();
        let sooner = !constants.is_empty() && {
            let mut reading = canon(&t.pat);
            specialize_block(&mut reading, &constants);
            t.leading_reads_of(&canon(&reading)).admits(unstable)
        };
        if !sooner {
            return refused("unstable_argument");
        }
    }
    let Some(returned) = t.returns.iter().map(|l| b.locals.get(l).cloned()).collect::<Option<Vec<_>>>() else {
        return refused("returned_local_unbound");
    };
    if returned.iter().any(|local| !t.captures.never_reassigned(local)) && closures_capture_any(cwin, &returned) {
        return refused("returned_local_shared");
    }
    let handed_back = t.returns_parameter.as_ref().filter(|param| t.written_params.contains(param)).and_then(|param| b.locals.get(param).cloned());
    let mut callee_locals: FxHashSet<RcLocal> = b.locals.into_values().collect();
    for l in returned.iter().chain(&handed_back) {
        callee_locals.remove(l);
    }
    if !t.select_truthy.iter().all(|param| {
        t.param_order.iter().position(|p| p == param).and_then(|at| args.get(at)).is_some_and(crate::select_value::known_truthy)
    }) {
        return refused("select_arm_not_truthy");
    }
    let mut inferred = None;
    if let Some((param, _)) = &t.inferred {
        if !specialization_is_honest(t, cwin, &args) {
            return refused("specialization_no_larger_than_call");
        }
        inferred = Some(param.clone());
    }
    Some(Unified {
        args: args.into_iter().map(crate::untruncated).collect(),
        result: b.result,
        callee_locals,
        returned,
        inferred,
        written,
        first_moved,
    })
}

fn resolve_equations(t: &Target, b: &mut Bindings, current_func: Option<FnPtr>) -> Result<(), Option<&'static str>> {
    let Some(helpers) = t.fold.as_deref() else { return Ok(()) };
    let equations = std::mem::take(&mut b.equations);
    if equations.is_empty() {
        return if b.truth_folded { Ok(()) } else { Err(None) };
    }
    if equations.iter().any(|(pattern, _)| t.fold_roots.iter().any(|root| rvalue_exact_eq(root, pattern))) {
        return Err(Some("fold_whole_value"));
    }
    let caller = t.lines.as_ref().and_then(|lines| lines.caller(current_func));
    let inside = |pattern: &RValue, literal: &Literal| match (literal, &t.lines, caller, t.proto) {
        (Literal::Number(number), Some(lines), Some(caller), Some(helper)) => {
            lines.copies.constant_in_copies(Some(caller), helper, number.to_bits())
        }
        (Literal::String(site), ..) => text_concat(pattern) && {
            let RValue::Binary(binary) = pattern else { unreachable!() };
            [&binary.left, &binary.right].iter().any(|side| {
                matches!(side.as_ref(), RValue::Literal(Literal::String(text)) if !text.is_empty() && site.windows(text.len()).any(|window| window == text.as_slice()))
            })
        },
        _ => false,
    };
    if !equations.iter().all(|(pattern, literal)| inside(pattern, literal)) {
        return Err(Some("fold_constant_outside_copies"));
    }
    let mut known = FxHashMap::default();
    let mut unknowns = Vec::new();
    for param in &t.param_order {
        if !t.params.contains(param) || !equations.iter().any(|(pattern, _)| fold::reads(pattern, param) > 0) {
            continue;
        }
        match b.params.get(param) {
            Some(RValue::Literal(literal)) => {
                known.insert(param.clone(), fold::Value::of(literal).ok_or(Some("fold_argument_not_constant"))?);
            }
            Some(_) => return Err(Some("fold_argument_not_constant")),
            None => unknowns.push(param.clone()),
        }
    }
    let solved = fold::solve_equations(&equations, &known, &unknowns, helpers).ok_or(Some("fold_unsolved"))?;
    for (param, value) in solved {
        if matches!(value, fold::Value::Number(number) if !number.is_finite()) {
            return Err(Some("fold_unsolved"));
        }
        b.params.insert(param, RValue::Literal(value.literal()));
    }
    Ok(())
}

fn result_writes_are_terminal(stmts: &[Statement], r: &RcLocal) -> bool {
    let last = stmts.iter().rposition(|s| !is_match_trivia(s));
    stmts.iter().enumerate().all(|(k, statement)| {
        let mut closure_writes = FxHashSet::default();
        match statement {
            Statement::Assign(assign) if Some(k) == last && is_plain_local_write(assign, r) => {
                collect_written_in_closures(&assign.right[0], &mut closure_writes);
                !closure_writes.contains(r)
            }
            Statement::If(branch) if Some(k) == last => {
                collect_written_in_closures(&branch.condition, &mut closure_writes);
                !closure_writes.contains(r)
                    && result_writes_are_terminal(&branch.then_block.lock().0, r)
                    && result_writes_are_terminal(&branch.else_block.lock().0, r)
            }
            other => !block_writes_local(std::slice::from_ref(other), r),
        }
    })
}

fn try_unify_site_any(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    if !charge_unify(t, cwin) {
        return None;
    }
    try_unify_site(t, cwin, current_func).or_else(|| try_unify_specialized_site(t, cwin, current_func))
}

fn try_unify_declared_result(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    if !charge_unify(t, cwin) {
        return None;
    }
    try_unify_seeded(t, cwin, current_func, Bindings { elide_nil: true, ..Bindings::default() })
        .or_else(|| try_unify_specialized_site(t, cwin, current_func))
}

fn charge_unify(t: &Target, _cwin: &[Statement]) -> bool {
    t.search.spend(t.pat_nodes)
}

fn plain_kinds_may_match(t: &Target, window: &[Statement]) -> bool {
    if t.specializable || !t.written_params.is_empty() {
        return true;
    }
    let mut real = window.iter().filter(|s| !is_match_trivia(s));
    t.pat.iter().all(|pattern| {
        real.next().is_some_and(|site| {
            std::mem::discriminant(site) == std::mem::discriminant(pattern)
                || matches!(
                    (pattern, site),
                    (Statement::Assign(_) | Statement::Return(_), Statement::If(_))
                        | (Statement::Return(_), Statement::Assign(_))
                )
        })
    })
}

fn charge_window(t: &Target, window: &[Statement]) -> bool {
    !t.search.exhausted() && t.search.spend(window.iter().map(dbg_stmt_node_count).sum())
}

fn try_unify_cps_site(
    t: &Target,
    window: &[Statement],
    cwin: &[Statement],
    continuation: &[Statement],
    current_func: Option<FnPtr>,
) -> Option<Unified> {
    if !t.cps_loop_return
        || continuation.is_empty()
        || !sequence_has_return_tail(continuation)
        || has_depth_zero_loop_control(continuation, 0)
        || !charge_unify(t, cwin)
    {
        return None;
    }
    let continuation = canon(continuation);
    if tail_copy_falls_through(window, &continuation) {
        return None;
    }
    let mut bindings = Bindings::default();
    if !cps_unify_block(t, &t.pat, cwin, &continuation, true, &mut bindings) {
        return None;
    }
    finish_unified(t, cwin, bindings, current_func)
}

fn cps_unify_block(
    t: &Target,
    pattern: &[Statement],
    candidate: &[Statement],
    continuation: &[Statement],
    allow_fallthrough_continuation: bool,
    bindings: &mut Bindings,
) -> bool {
    if candidate.len() < pattern.len() {
        return false;
    }

    let mut trial = bindings.clone();
    for (index, (left, right)) in pattern.iter().zip(&candidate[..pattern.len()]).enumerate() {
        let statement_reaches_callee_end =
            allow_fallthrough_continuation && index + 1 == pattern.len();
        if !cps_unify_stmt(
            t,
            left,
            right,
            continuation,
            statement_reaches_callee_end,
            &mut trial,
        ) {
            return false;
        }
    }

    let suffix = &candidate[pattern.len()..];
    if !suffix.is_empty() {
        if !allow_fallthrough_continuation {
            return false;
        }
        let suffix = canon(suffix);
        if !crate::factor_common_tails::block_alpha_eq(continuation, &suffix) {
            return false;
        }
    }
    *bindings = trial;
    true
}

fn cps_unify_stmt(
    t: &Target,
    pattern: &Statement,
    candidate: &Statement,
    continuation: &[Statement],
    reaches_callee_end: bool,
    bindings: &mut Bindings,
) -> bool {
    let ctx = t.ctx();
    match (pattern, candidate) {
        (Statement::If(left), Statement::If(right)) => {
            unify_rvalue(&ctx, &left.condition, &right.condition, bindings).is_ok()
                && cps_unify_block(
                    t,
                    &left.then_block.lock().0,
                    &right.then_block.lock().0,
                    continuation,
                    reaches_callee_end,
                    bindings,
                )
                && cps_unify_block(
                    t,
                    &left.else_block.lock().0,
                    &right.else_block.lock().0,
                    continuation,
                    reaches_callee_end,
                    bindings,
                )
        }
        (Statement::GenericFor(left), Statement::GenericFor(right)) => {
            left.res_locals.len() == right.res_locals.len()
                && left.right.len() == right.right.len()
                && left
                    .res_locals
                    .iter()
                    .zip(&right.res_locals)
                    .all(|(pl, cl)| unify_local(&ctx, pl, cl, bindings).is_ok())
                && left
                    .right
                    .iter()
                    .zip(&right.right)
                    .all(|(pl, cl)| unify_rvalue(&ctx, pl, cl, bindings).is_ok())
                && cps_unify_loop_body(
                    t,
                    &left.block.lock().0,
                    &right.block.lock().0,
                    continuation,
                    bindings,
                )
        }
        (Statement::NumericFor(left), Statement::NumericFor(right)) => {
            unify_rvalue(&ctx, &left.initial, &right.initial, bindings).is_ok()
                && unify_rvalue(&ctx, &left.limit, &right.limit, bindings).is_ok()
                && unify_rvalue(&ctx, &left.step, &right.step, bindings).is_ok()
                && unify_local(&ctx, &left.counter, &right.counter, bindings).is_ok()
                && cps_unify_loop_body(
                    t,
                    &left.block.lock().0,
                    &right.block.lock().0,
                    continuation,
                    bindings,
                )
        }
        (Statement::While(left), Statement::While(right)) => {
            unify_rvalue(&ctx, &left.condition, &right.condition, bindings).is_ok()
                && cps_unify_loop_body(
                    t,
                    &left.block.lock().0,
                    &right.block.lock().0,
                    continuation,
                    bindings,
                )
        }
        (Statement::Repeat(left), Statement::Repeat(right)) => {
            unify_rvalue(&ctx, &left.condition, &right.condition, bindings).is_ok()
                && cps_unify_loop_body(
                    t,
                    &left.block.lock().0,
                    &right.block.lock().0,
                    continuation,
                    bindings,
                )
        }
        (Statement::Return(_), _) => false,
        _ => unify_stmt(t, pattern, candidate, bindings).is_ok(),
    }
}

fn cps_unify_loop_body(
    t: &Target,
    pattern: &[Statement],
    candidate: &[Statement],
    continuation: &[Statement],
    bindings: &mut Bindings,
) -> bool {
    if !block_has_return(pattern) {
        let mut exact = bindings.clone();
        if cps_unify_block(t, pattern, candidate, continuation, false, &mut exact) {
            *bindings = exact;
            return true;
        }
    }
    cps_unify_loop_exit(t, pattern, candidate, continuation, bindings)
}

fn cps_unify_loop_exit(
    t: &Target,
    pattern: &[Statement],
    candidate: &[Statement],
    continuation: &[Statement],
    bindings: &mut Bindings,
) -> bool {
    let [Statement::If(pattern_guard)] = pattern else {
        return false;
    };
    let Some((Statement::If(candidate_guard), copied_continuation)) = candidate.split_first()
    else {
        return false;
    };
    let pattern_then = pattern_guard.then_block.lock();
    let pattern_else = pattern_guard.else_block.lock();
    let candidate_then = candidate_guard.then_block.lock();
    let candidate_else = candidate_guard.else_block.lock();
    if !pattern_else.0.is_empty()
        || !matches!(pattern_then.0.as_slice(), [Statement::Return(ret)] if ret.values.is_empty())
        || !candidate_else.0.is_empty()
    {
        return false;
    }

    let ctx = t.ctx();
    if copied_continuation.is_empty() && sequence_has_return_tail(&candidate_then.0) {
        let candidate_then = canon(&candidate_then.0);
        let continuation_equal =
            crate::factor_common_tails::block_alpha_eq(continuation, &candidate_then);
        if continuation_equal {
            let mut trial = bindings.clone();
            if unify_rvalue(
                &ctx,
                &pattern_guard.condition,
                &candidate_guard.condition,
                &mut trial,
            )
            .is_ok()
            {
                *bindings = trial;
                return true;
            }
        }
    }

    if !matches!(candidate_then.0.as_slice(), [Statement::Continue(_)]) {
        return false;
    }
    let mut trial = bindings.clone();
    if unify_rvalue(
        &ctx,
        &pattern_guard.condition,
        &negate_canon(candidate_guard.condition.clone()),
        &mut trial,
    )
    .is_err()
    {
        return false;
    }
    if !sequence_has_return_tail(copied_continuation) {
        return false;
    }
    let copied = canon(copied_continuation);
    let equal = crate::factor_common_tails::block_alpha_eq(&continuation, &copied);
    if equal {
        *bindings = trial;
    }
    equal
}

fn head_refused(t: &Target, stmts: &[Statement]) -> bool {
    !t.cps_loop_return && !may_specialize(t) && leading_statement_refused(t, stmts)
}

fn leading_statement_refused(t: &Target, stmts: &[Statement]) -> bool {
    match stmts.iter().find(|statement| !is_match_trivia(statement)) {
        Some(head @ (Statement::Assign(_) | Statement::Call(_) | Statement::MethodCall(_))) => {
            unify_stmt(t, &t.pat[0], head, &mut Bindings::default()).is_err()
        }
        _ => false,
    }
}

fn leading_prefix_refused(t: &Target, stmts: &[Statement]) -> bool {
    let mut b = Bindings::default();
    let site = stmts.iter().filter(|statement| !is_match_trivia(statement));
    for (pattern, statement) in t.pat[..t.prefix_len].iter().zip(site) {
        let plain = match statement {
            Statement::Assign(assign) => !assign.right.is_empty(),
            Statement::Call(_) | Statement::MethodCall(_) => true,
            _ => false,
        };
        if !plain {
            return false;
        }
        if unify_stmt(t, pattern, statement, &mut b).is_err() {
            return true;
        }
    }
    false
}

fn may_specialize(t: &Target) -> bool {
    (t.specializable && !t.params.is_empty()) || (1..=MAX_TRUTH_PARAMS).contains(&t.truth_params.len())
}

fn try_unify_specialized_site(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    let unified = try_seeded_specialization(t, cwin, current_func, &Bindings::default())
        .or_else(|| try_inferred_constant(t, cwin, current_func))?;
    if t.lines.as_ref().is_some_and(|lines| lines.absent(current_func, t.proto)) {
        return refused("specialization_outside_copies");
    }
    Some(unified)
}

fn leading_scalar_snapshot(stmts: &[Statement]) -> Option<(&RcLocal, &RValue, usize)> {
    let [Statement::Assign(assign), Statement::Call(call), ..] = stmts else { return None };
    let ([LValue::Local(local)], [value]) = (assign.left.as_slice(), assign.right.as_slice()) else { return None };
    let named = local.0.0.lock().0.is_some();
    if !assign.prefix || assign.parallel || assign.compound || local.preserve_binding()
        || (named && !crate::inline_temps::is_generated_temp(local))
    { return None; }
    let argument = call.arguments.iter().position(|value| matches!(value, RValue::Local(read) if read == local))?;
    Some((local, value, argument))
}

fn concat_literal(value: &RValue) -> bool {
    matches!(value, RValue::Literal(Literal::String(_) | Literal::Number(_)))
        && crate::effects::intrinsic(value, &|_| false).is_total_pure()
}

fn specializable_leading_concat(stmts: &[Statement], params: &FxHashSet<RcLocal>,
    captures: &crate::deinline_safety::CaptureSafety) -> bool {
    let Some((local, RValue::Binary(binary), _)) = leading_scalar_snapshot(stmts) else { return false };
    if !captures.unique_function_bodies() || captures.dynamic_environment() { return false; }
    let parameter = |value: &RValue| matches!(value, RValue::Local(read) if params.contains(read));
    binary.operation == BinaryOperation::Concat
        && [&*binary.left, &*binary.right].into_iter().all(|value| concat_literal(value) || parameter(value))
        && (parameter(&binary.left) || parameter(&binary.right))
        && !params.contains(local) && captures.uncaptured(local) && captures.never_reassigned(local)
        && count_local_reads(stmts, local) == 1
}

fn expand_leading_scalar_snapshot(stmts: &mut Vec<Statement>) -> bool {
    let Some((_, value, argument)) = leading_scalar_snapshot(stmts) else { return false };
    let value = value.clone();
    let Statement::Call(call) = &mut stmts[1] else { unreachable!() };
    call.arguments[argument] = value;
    stmts.remove(0);
    true
}

fn fold_specialized_leading_concat(t: &Target, specialized: &mut Vec<Statement>) -> bool {
    if t.kind != TKind::Void || t.orphan.is_some()
        || !specializable_leading_concat(&t.pat, &t.params, &t.captures)
    { return false; }
    let Some((local, value, _)) = leading_scalar_snapshot(specialized) else { return false };
    if leading_scalar_snapshot(&t.pat).is_none_or(|(original, _, _)| original != local) { return false; }
    let nodes = match value {
        RValue::Literal(Literal::String(_)) => 1,
        RValue::Binary(binary) if binary.operation == BinaryOperation::Concat
            && concat_literal(&binary.left) && concat_literal(&binary.right) => 3,
        _ => return false,
    };
    let summary = crate::effects::Summary { effects: crate::effects::Effects::ALLOCATION, nodes, exhausted: false };
    if !crate::evaluation_order::can_sink_with_summary(&specialized[1], local, value,
        &|read| !t.captures.uncaptured(read), &|_| false, summary)
    { return false; }
    expand_leading_scalar_snapshot(specialized)
}

fn folds_builtin_of_written_literal(t: &Target, params: &FxHashMap<RcLocal, RValue>) -> bool {
    fn folds(value: &RValue, constant: &[RcLocal]) -> bool {
        match value {
            RValue::Call(call) | RValue::Select(Select::Call(call))
                if fold::specialization_folds(call)
                    && call.arguments.iter().any(|argument| constant.iter().any(|local| fold::reads(argument, local) > 0)) => true,
            RValue::Closure(_) => false,
            _ => !value.visit_rvalues(&mut |child| !folds(child, constant)),
        }
    }
    fn block(stmts: &[Statement], constant: &mut Vec<RcLocal>) -> bool {
        stmts.iter().any(|statement| {
            if let Statement::Assign(assign) = statement
                && assign.prefix
                && let ([LValue::Local(local)], [value]) = (assign.left.as_slice(), assign.right.as_slice())
                && constant.iter().any(|read| fold::reads(value, read) > 0)
            {
                constant.push(local.clone());
            }
            !visit_stmt_rvalues(statement, &mut |value| !folds(value, constant))
                || nested_blocks(statement).iter().any(|nested| block(&nested.lock().0, constant))
        })
    }
    let mut constant: Vec<RcLocal> = t.param_order.iter().enumerate()
        .filter(|(index, param)| matches!(params.get(*param), Some(RValue::Literal(_))) && t.captures.literal_argument(&t.f_local, *index))
        .map(|(_, param)| param.clone())
        .collect();
    !constant.is_empty() && block(&t.pat, &mut constant)
}

fn pattern_numbers(pat: &[Statement]) -> FxHashSet<u64> {
    fn numbers_in(value: &RValue, numbers: &mut FxHashSet<u64>) {
        match value {
            RValue::Literal(Literal::Number(number)) => {
                numbers.insert(number.to_bits());
            }
            RValue::Closure(_) => {}
            _ => {
                value.visit_rvalues(&mut |child| {
                    numbers_in(child, numbers);
                    true
                });
            }
        }
    }
    fn block(stmts: &[Statement], numbers: &mut FxHashSet<u64>) {
        for statement in stmts {
            visit_stmt_rvalues(statement, &mut |rvalue| {
                numbers_in(rvalue, numbers);
                true
            });
            for nested in nested_blocks(statement) {
                block(&nested.lock().0, numbers);
            }
        }
    }
    let mut numbers = FxHashSet::default();
    block(pat, &mut numbers);
    numbers
}

fn foldable_statements(pat: &[Statement], params: &FxHashSet<RcLocal>) -> (usize, bool) {
    let no_helpers = fold::PureHelpers::default();
    let mut folded: Vec<RcLocal> = Vec::new();
    let constant = |local: &RcLocal, folded: &[RcLocal]| params.contains(local) || folded.contains(local);
    let decided = |value: &RValue, folded: &[RcLocal]| {
        params.iter().chain(folded).any(|local| fold::reads(value, local) > 0)
            && fold::foldable(value, &|local| constant(local, folded), &no_helpers)
    };
    let mut count = 0;
    let mut head = false;
    for (index, statement) in pat.iter().enumerate() {
        let folds = match statement {
            Statement::Assign(assign) if assign.prefix && !assign.parallel => {
                if let ([LValue::Local(local)], [value]) = (assign.left.as_slice(), assign.right.as_slice())
                    && !matches!(value, RValue::Literal(_) | RValue::Local(_) | RValue::Closure(_))
                    && decided(value, &folded)
                {
                    folded.push(local.clone());
                    true
                } else {
                    false
                }
            }
            Statement::If(branch) => !folded.is_empty() && decided(&branch.condition, &folded),
            _ => false,
        };
        count += usize::from(folds);
        head |= folds && index == 0;
    }
    (count, head)
}

fn through_parameter_locals(t: &Target) -> Option<Vec<Statement>> {
    let mut locals = FxHashMap::default();
    for statement in &t.pat {
        if let Statement::Assign(assign) = statement
            && let (true, false, [LValue::Local(local)], [value]) = (assign.prefix, assign.parallel, assign.left.as_slice(), assign.right.as_slice())
            && !matches!(value, RValue::Literal(_) | RValue::Local(_) | RValue::Closure(_))
            && let reads = value.values_read()
            && !reads.is_empty()
            && reads.iter().all(|read| t.params.contains(*read))
        {
            locals.insert(local.clone(), value.clone());
        }
    }
    if locals.is_empty() {
        return None;
    }
    let mut pattern = canon(&t.pat);
    drop_declarations(&mut pattern, &locals);
    specialize_block(&mut pattern, &locals);
    specialize_lvalue_keys(&mut pattern, &locals);
    Some(pattern)
}

fn fold_constant_locals(stmts: &mut Vec<Statement>, pattern: &[Statement]) -> bool {
    let mut own = FxHashMap::default();
    constant_declarations(pattern, &mut own);
    loop {
        let mut constants = FxHashMap::default();
        constant_declarations(stmts, &mut constants);
        constants.retain(|local, _| {
            !own.contains_key(local) && assignments(stmts, local) == 1 && !closures_capture_any(stmts, std::slice::from_ref(local))
        });
        if constants.is_empty() {
            return true;
        }
        drop_declarations(stmts, &constants);
        specialize_block(stmts, &constants);
        specialize_lvalue_keys(stmts, &constants);
        if constants.keys().any(|local| local_queries::reads(stmts, local)) {
            return false;
        }
    }
}

fn propagate_literal_locals(stmts: &mut Vec<Statement>) -> bool {
    fn store_of(statement: &Statement) -> Option<&RcLocal> {
        match statement {
            Statement::Assign(assign) if !assign.parallel && !assign.compound && assign.right.len() == 1 => match assign.left.as_slice() {
                [LValue::Local(local)] => Some(local),
                _ => None,
            },
            _ => None,
        }
    }
    let mut candidates: FxHashSet<RcLocal> = stmts
        .iter()
        .filter(|statement| matches!(statement, Statement::Assign(assign) if assign.prefix))
        .filter_map(store_of)
        .cloned()
        .collect();
    candidates.retain(|local| {
        assignments(stmts, local) == stmts.iter().filter(|statement| store_of(statement) == Some(local)).count()
            && !closures_capture_any(stmts, std::slice::from_ref(local))
    });
    let values = loop {
        let mut known = FxHashMap::default();
        let mut stores = Vec::new();
        let mut failed = None;
        for statement in stmts.iter() {
            let Some(local) = store_of(statement).filter(|local| candidates.contains(*local)) else { continue };
            let Statement::Assign(assign) = statement else { unreachable!() };
            let mut value = assign.right[0].clone();
            specialize_rvalue(&mut value, &known);
            let value = value.reduce();
            if !matches!(value, RValue::Literal(_)) {
                failed = Some(local.clone());
                break;
            }
            known.insert(local.clone(), value.clone());
            stores.push(value);
        }
        match failed {
            Some(local) => {
                candidates.remove(&local);
            }
            None => break stores,
        }
    };
    if candidates.is_empty() {
        return false;
    }
    let mut known = FxHashMap::default();
    let mut values = values.into_iter();
    let mut out = Vec::with_capacity(stmts.len());
    for statement in std::mem::take(stmts) {
        if let Some(local) = store_of(&statement).filter(|local| candidates.contains(*local)) {
            known.insert(local.clone(), values.next().unwrap());
            continue;
        }
        let mut one = vec![statement];
        specialize_block(&mut one, &known);
        specialize_lvalue_keys(&mut one, &known);
        out.extend(one);
    }
    *stmts = out;
    !candidates.iter().any(|local| local_queries::reads(stmts, local))
}

fn constant_declarations(stmts: &[Statement], out: &mut FxHashMap<RcLocal, RValue>) {
    for statement in stmts {
        if let Statement::Assign(assign) = statement
            && assign.prefix
            && !assign.parallel
            && !assign.compound
            && let ([LValue::Local(local)], [value @ RValue::Literal(Literal::Nil | Literal::Boolean(_) | Literal::Number(_) | Literal::String(_))]) =
                (assign.left.as_slice(), assign.right.as_slice())
        {
            out.insert(local.clone(), value.clone());
        }
        for block in nested_blocks(statement) {
            constant_declarations(&block.lock().0, out);
        }
    }
}

fn assignments(stmts: &[Statement], local: &RcLocal) -> usize {
    stmts
        .iter()
        .map(|statement| {
            let own = matches!(statement, Statement::Assign(assign) if assign.left.iter().any(|left| matches!(left, LValue::Local(written) if written == local)));
            own as usize + nested_blocks(statement).iter().map(|block| assignments(&block.lock().0, local)).sum::<usize>()
        })
        .sum()
}

fn drop_declarations(stmts: &mut Vec<Statement>, locals: &FxHashMap<RcLocal, RValue>) {
    stmts.retain(|statement| {
        !matches!(statement, Statement::Assign(assign) if assign.prefix && matches!(assign.left.as_slice(), [LValue::Local(local)] if locals.contains_key(local)))
    });
    for statement in stmts.iter() {
        for block in nested_blocks(statement) {
            drop_declarations(&mut block.lock().0, locals);
        }
    }
}

fn specialize_lvalue_keys(stmts: &mut [Statement], bindings: &FxHashMap<RcLocal, RValue>) {
    for statement in stmts.iter_mut() {
        if let Statement::Assign(assign) = statement {
            for left in &mut assign.left {
                if let LValue::Index(index) = left {
                    specialize_rvalue(&mut index.left, bindings);
                    specialize_rvalue(&mut index.right, bindings);
                }
            }
        }
        for block in nested_blocks(statement) {
            specialize_lvalue_keys(&mut block.lock().0, bindings);
        }
    }
}

fn try_seeded_specialization(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>, site: &Bindings) -> Option<Unified> {
    if !t.specializable || t.params.is_empty() {
        return None;
    }

    let mut seed = Bindings::default();
    seed_unify_block(t, &t.pat, cwin, &mut seed);
    let complete_seed = |seed: &Bindings| seed.params.values().any(|value| matches!(value, RValue::Literal(_)))
        && t.param_order.iter().all(|param| seed.params.contains_key(param) || t.unread.contains(param));
    if !complete_seed(&seed) && t.kind == TKind::Void && t.orphan.is_none()
        && specializable_leading_concat(&t.pat, &t.params, &t.captures)
    {
        let mut seed_pattern = canon(&t.pat);
        if expand_leading_scalar_snapshot(&mut seed_pattern) {
            seed = Bindings::default();
            seed_unify_block(t, &seed_pattern, cwin, &mut seed);
        }
    }
    if !complete_seed(&seed)
        && let Some(aligned) = seed_aligned(t, cwin)
    {
        seed = aligned;
    }
    if !complete_seed(&seed)
        && let Some(through) = t.through.get_or_init(|| through_parameter_locals(t))
    {
        let no_helpers = fold::PureHelpers::default();
        let helpers = t.fold.as_deref().unwrap_or(&no_helpers);
        let mut deep = Bindings::default();
        seed_unify_block_in(&MatchCtx { fold: Some(helpers), ..t.ctx() }, through, cwin, &mut deep);
        if solve_seed_equations(t, &mut deep, helpers).is_some() && complete_seed(&deep) {
            seed = deep;
        }
    }
    for param in seed.truths.clone() {
        if matches!(seed.params.get(&param), Some(RValue::Literal(Literal::Nil))) {
            let literal = falsy_argument(t, &param);
            if literal == Literal::Nil {
                if !seed.left_out.contains(&param) { seed.left_out.push(param.clone()); }
            } else {
                seed.params.insert(param, RValue::Literal(literal));
            }
        }
    }
    if !seed
        .params
        .values()
        .any(|value| matches!(value, RValue::Literal(_)))
    {
        return None;
    }
    let missing: Vec<RcLocal> = t.param_order.iter().filter(|param| !seed.params.contains_key(*param) && !t.unread.contains(*param)).cloned().collect();
    if !missing.is_empty() {
        let mut probe = canon(&t.pat);
        specialize_block(&mut probe, &seed.params);
        if !fold_constant_locals(&mut probe, &t.pat) || missing.iter().any(|param| local_queries::reads(&probe, param)) {
            return None;
        }
        for param in missing {
            seed.params.insert(param, RValue::Literal(Literal::Nil));
        }
    }
    if seed
        .params
        .iter()
        .any(|(param, value)| is_identity_producing(value) && count_local_reads(&t.pat, param) > 1)
    {
        return None;
    }

    if folds_builtin_of_written_literal(t, &seed.params) {
        return refused("folded_builtin_of_written_literal");
    }
    let mut specialized = canon(&t.pat);
    specialize_block(&mut specialized, &seed.params);
    if !fold_constant_locals(&mut specialized, &t.pat) {
        return None;
    }
    fold_specialized_table_stores(&mut specialized);
    call_unread_specialized_locals(&mut specialized);
    let mut specialized = canon(&specialized);

    let fresh = || Bindings { params: seed.params.clone(), result: site.result.clone(), assigned: site.assigned, ..Bindings::default() };
    let mut verified = fresh();
    if unify_block(t, &specialized, cwin, &mut verified).is_err() {
        let snapshots = t.orphan.is_none() && {
            let concat = fold_specialized_leading_concat(t, &mut specialized);
            let imports = crate::fold_import_callees::fold_specialized_import_callees(&mut specialized, &t.captures);
            concat || imports
        };
        verified = fresh();
        if !snapshots || unify_block(t, &specialized, cwin, &mut verified).is_err() {
            if !propagate_literal_locals(&mut specialized) {
                return None;
            }
            specialized = canon(&specialized);
            verified = fresh();
            unify_block(t, &specialized, cwin, &mut verified).ok()?;
        }
    }
    let constants: FxHashMap<RcLocal, RValue> =
        seed.params.iter().filter(|(_, value)| matches!(value, RValue::Literal(_))).map(|(p, v)| (p.clone(), v.clone())).collect();
    let mut reading = canon(&t.pat);
    specialize_block(&mut reading, &constants);
    let leading = if fold_constant_locals(&mut reading, &t.pat) { t.leading_reads_of(&reading) } else { t.leading().clone() };
    let mut unified = finish_unified_reading(t, cwin, verified, current_func, &leading)?;
    while matches!(unified.args.last(), Some(RValue::Literal(Literal::Nil)))
        && seed.left_out.contains(&t.param_order[unified.args.len() - 1])
    {
        unified.args.pop();
    }
    if unified.inferred.is_none() {
        unified.inferred = seed.truths.first().cloned();
    }
    if !specialization_is_honest(t, cwin, &unified.args) {
        return refused("specialization_no_larger_than_call");
    }
    Some(unified)
}

fn specialization_is_honest(t: &Target, cwin: &[Statement], args: &[RValue]) -> bool {
    fn nodes(value: &RValue) -> usize {
        if is_import_path(value) {
            return 1;
        }
        if let RValue::Closure(closure) = value {
            return 1 + closure.function.0.lock().body.0.iter().map(statement_nodes).sum::<usize>();
        }
        let mut count = 1;
        value.visit_rvalues(&mut |child| {
            count += nodes(child);
            true
        });
        count
    }
    fn statement_nodes(statement: &Statement) -> usize {
        let mut count = 1;
        visit_stmt_rvalues(statement, &mut |value| {
            count += nodes(value);
            true
        });
        let blocks: Vec<&Arc<Mutex<Block>>> = match statement {
            Statement::If(branch) => vec![&branch.then_block, &branch.else_block],
            Statement::While(node) => vec![&node.block],
            Statement::Repeat(node) => vec![&node.block],
            Statement::NumericFor(node) => vec![&node.block],
            Statement::GenericFor(node) => vec![&node.block],
            _ => Vec::new(),
        };
        count + blocks.into_iter().map(|block| block.lock().0.iter().map(statement_nodes).sum::<usize>()).sum::<usize>()
    }
    let window: usize = cwin.iter().map(statement_nodes).sum();
    let call = 2 + usize::from(t.kind == TKind::Value) + args.iter().map(nodes).sum::<usize>();
    window > call
}

const MAX_TRUTH_PARAMS: usize = 2;

fn try_inferred_constant(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    if t.truth_params.is_empty() || t.truth_params.len() > MAX_TRUTH_PARAMS {
        return None;
    }
    for (index, param) in t.truth_params.iter().enumerate() {
        let optional = t.optional_params.contains(param);
        let truthy = try_truth(t, cwin, current_func, index, InferredTruth::True);
        let preferred = if falsy_argument(t, param) == Literal::Nil { InferredTruth::Nil } else { InferredTruth::False };
        let other = if preferred == InferredTruth::Nil { InferredTruth::False } else { InferredTruth::Nil };
        let falsy = try_truth(t, cwin, current_func, index, preferred)
            .or_else(|| try_truth(t, cwin, current_func, index, other));
        match (truthy, falsy) {
            (Some(_), Some(unified)) if optional && t.trailing(param) => return Some(unified),
            (Some(_), Some(_)) => return None,
            (Some(unified), None) | (None, Some(unified)) => return Some(unified),
            (None, None) => {}
        }
    }
    try_site_constant(t, cwin, current_func)
}

fn try_site_constant(t: &Target, cwin: &[Statement], current_func: Option<FnPtr>) -> Option<Unified> {
    const MAX_CANDIDATES: usize = 4;
    fn each_value(stmts: &[Statement], visit: &mut impl FnMut(&RValue)) {
        for statement in stmts {
            statement.traverse_rvalues_ref(&mut |value| visit(value));
            for block in nested_blocks(statement) {
                each_value(&block.lock().0, visit);
            }
        }
    }
    let tested = t.type_tested.get_or_init(|| {
        let mut tested = TypeTested { params: Vec::new(), literals: Vec::new(), specialized: Default::default() };
        each_value(&t.pat, &mut |value| {
            if let RValue::Literal(literal) = value {
                tested.literals.push(literal.clone());
            }
            if let Some(param) = type_tested_param(value).filter(|param| t.truth_params.contains(param) && !tested.params.contains(param)) {
                tested.params.push(param.clone());
            }
        });
        tested.params.sort_by_key(|param| t.truth_params.iter().position(|other| other == param));
        tested
    });
    if tested.params.is_empty() {
        return None;
    }
    let mut candidates: Vec<Literal> = Vec::new();
    each_value(cwin, &mut |value| {
        if let RValue::Literal(literal @ (Literal::String(_) | Literal::Number(_))) = value
            && !tested.literals.contains(literal)
            && !candidates.contains(literal)
        {
            candidates.push(literal.clone());
        }
    });
    if candidates.is_empty() || candidates.len() > MAX_CANDIDATES {
        return None;
    }
    let mut found = None;
    for param in &tested.params {
        for literal in &candidates {
            let specialized = tested.specialized(t, param, literal);
            if specialized.len() != cwin.len() || !charge_unify(t, cwin) {
                continue;
            }
            let mut bindings = Bindings::default();
            if unify_block(t, &specialized, cwin, &mut bindings).is_err() || bindings.params.contains_key(param) {
                continue;
            }
            bindings.params.insert(param.clone(), RValue::Literal(literal.clone()));
            let Some(mut unified) = finish_unified(t, cwin, bindings, current_func) else { continue };
            unified.inferred = Some(param.clone());
            if found.is_some() {
                return None;
            }
            found = Some(unified);
        }
    }
    let unified = found?;
    if !specialization_is_honest(t, cwin, &unified.args) {
        return refused("specialization_no_larger_than_call");
    }
    Some(unified)
}

struct TypeTested {
    params: Vec<RcLocal>,
    literals: Vec<Literal>,
    specialized: std::cell::RefCell<std::collections::VecDeque<(RcLocal, Literal, std::rc::Rc<Vec<Statement>>)>>,
}

impl TypeTested {
    fn specialized(&self, t: &Target, param: &RcLocal, literal: &Literal) -> std::rc::Rc<Vec<Statement>> {
        const KEPT: usize = 16;
        let mut kept = self.specialized.borrow_mut();
        if let Some((_, _, body)) = kept.iter().find(|(given, value, _)| given == param && value == literal) {
            return body.clone();
        }
        let mut specialized = canon(&t.pat);
        specialize_block(&mut specialized, &FxHashMap::from_iter([(param.clone(), RValue::Literal(literal.clone()))]));
        let body = std::rc::Rc::new(canon(&specialized));
        kept.truncate(KEPT - 1);
        kept.push_front((param.clone(), literal.clone(), body.clone()));
        body
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InferredTruth {
    True,
    False,
    Nil,
    Omitted,
}

impl InferredTruth {
    fn literal(self) -> Literal {
        match self {
            InferredTruth::True => Literal::Boolean(true),
            InferredTruth::False => Literal::Boolean(false),
            InferredTruth::Nil | InferredTruth::Omitted => Literal::Nil,
        }
    }
}

fn falsy_argument(t: &Target, param: &RcLocal) -> Literal {
    if t.optional_params.contains(param) || omittable(t, param) { Literal::Nil } else { Literal::Boolean(false) }
}

fn omittable(t: &Target, param: &RcLocal) -> bool {
    !t.optional_params.contains(param)
        && t.param_order.iter().position(|other| other == param).is_some_and(|at| at > 0)
        && t.trailing(param)
        && enables_only(&t.pat, param)
}

fn try_truth(
    t: &Target,
    cwin: &[Statement],
    current_func: Option<FnPtr>,
    index: usize,
    truth: InferredTruth,
) -> Option<Unified> {
    let param = &t.truth_params[index];
    let specialized = t
        .specializations
        .borrow_mut()
        .entry((index, truth))
        .or_insert_with(|| {
            let mut specialized = canon(&t.pat);
            let bindings = FxHashMap::from_iter([(param.clone(), RValue::Literal(truth.literal()))]);
            specialize_block(&mut specialized, &bindings);
            let specialized = canon(&specialized);
            (!specialized.is_empty() && (t.evidence || anchor_score(&specialized, &t.param_order) >= 2))
                .then(|| std::rc::Rc::new(specialized))
        })
        .clone()?;
    if specialized.len() != cwin.len() || !charge_unify(t, cwin) {
        return None;
    }
    let mut bindings = Bindings::default();
    unify_block(t, &specialized, cwin, &mut bindings).ok()?;
    if bindings.params.contains_key(param) {
        return refused("constant_parameter_still_read");
    }
    bindings.params.insert(param.clone(), RValue::Literal(truth.literal()));
    let mut unified = finish_unified(t, cwin, bindings, current_func)?;
    unified.inferred = Some(param.clone());
    if truth == InferredTruth::Nil
        && matches!(unified.args.last(), Some(RValue::Literal(Literal::Nil)))
        && t.param_order.get(unified.args.len() - 1) == Some(param)
    {
        unified.args.pop();
    }
    if !specialization_is_honest(t, cwin, &unified.args) {
        return refused("specialization_no_larger_than_call");
    }
    Some(unified)
}

fn enables_only(pattern: &[Statement], param: &RcLocal) -> bool {
    fn conjoined(condition: &RValue, param: &RcLocal) -> usize {
        if let RValue::Unary(not) = condition && not.operation == UnaryOperation::Not {
            return conjoined(&not.value, param);
        }
        let RValue::Binary(binary) = condition else { return 0 };
        let own = match binary.operation {
            BinaryOperation::And => matches!(&*binary.right, RValue::Local(local) if local == param),
            BinaryOperation::Or => matches!(&*binary.right, RValue::Unary(not)
                if not.operation == UnaryOperation::Not && matches!(&*not.value, RValue::Local(local) if local == param)),
            _ => return 0,
        };
        usize::from(own) + conjoined(&binary.left, param) + conjoined(&binary.right, param)
    }
    fn guards(stmts: &[Statement], param: &RcLocal) -> usize {
        stmts
            .iter()
            .map(|statement| {
                let own = match statement {
                    Statement::If(branch) if matches!(&branch.condition, RValue::Local(local) if local == param) => usize::from(branch.else_block.lock().0.is_empty()),
                    Statement::If(branch) => conjoined(&branch.condition, param),
                    _ => 0,
                };
                own + nested_blocks(statement).iter().map(|block| guards(&block.lock().0, param)).sum::<usize>()
            })
            .sum()
    }
    let found = guards(pattern, param);
    found > 0 && count_local_reads(pattern, param) == found
}

fn continues_pruned_branch(t: &Target, param: &RcLocal, stmts: &[Statement], end: usize) -> bool {
    fn same_shape(a: &[Statement], b: &[Statement]) -> bool {
        let mut a = a.iter().filter(|s| !is_match_trivia(s));
        let mut b = b.iter().filter(|s| !is_match_trivia(s));
        loop {
            match (a.next(), b.next()) {
                (None, None) => return true,
                (Some(x), Some(y)) if std::mem::discriminant(x) == std::mem::discriminant(y) => {}
                _ => return false,
            }
        }
    }
    let Some(Statement::If(site)) = (end..stmts.len()).find(|&k| !is_match_trivia(&stmts[k])).map(|k| &stmts[k]) else {
        return false;
    };
    t.pat.iter().any(|statement| {
        matches!(statement, Statement::If(pruned)
            if reads_local(&pruned.condition, param)
                && same_shape(&pruned.then_block.lock().0, &site.then_block.lock().0)
                && same_shape(&pruned.else_block.lock().0, &site.else_block.lock().0))
    })
}

fn truth_tested_params(
    pattern: &[Statement],
    params: &FxHashSet<RcLocal>,
    parameters: &[RcLocal],
) -> (Vec<RcLocal>, Vec<RcLocal>) {
    struct Found {
        truth: FxHashSet<RcLocal>,
        valued: FxHashSet<RcLocal>,
    }
    fn truth(value: &RValue, params: &FxHashSet<RcLocal>, found: &mut Found) {
        match value {
            RValue::Local(local) if params.contains(local) => {
                found.truth.insert(local.clone());
            }
            RValue::Unary(unary) if unary.operation == UnaryOperation::Not => truth(&unary.value, params, found),
            RValue::Binary(binary) if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) => {
                truth(&binary.left, params, found);
                truth(&binary.right, params, found);
            }
            other => {
                if let Some(param) = type_tested_param(other).filter(|param| params.contains(*param)) {
                    found.truth.insert(param.clone());
                }
                operands(other, params, found)
            }
        }
    }
    fn defaulted(binary: &Binary, params: &FxHashSet<RcLocal>, found: &mut Found) {
        if binary.operation == BinaryOperation::Or
            && let RValue::Local(local) = &*binary.left
            && params.contains(local)
        {
            found.valued.insert(local.clone());
        }
    }
    fn operands(value: &RValue, params: &FxHashSet<RcLocal>, found: &mut Found) {
        match value {
            RValue::Local(local) if params.contains(local) => {
                found.valued.insert(local.clone());
            }
            RValue::Unary(unary) if unary.operation == UnaryOperation::Not => truth(&unary.value, params, found),
            RValue::Binary(binary) if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or) => {
                defaulted(binary, params, found);
                truth(&binary.left, params, found);
                operands(&binary.right, params, found);
            }
            RValue::IfExpression(select) => {
                truth(&select.condition, params, found);
                operands(&select.then_value, params, found);
                operands(&select.else_value, params, found);
            }
            RValue::Closure(closure) => {
                for upvalue in &closure.upvalues {
                    let (Upvalue::Copy(local) | Upvalue::Ref(local)) = upvalue;
                    if params.contains(local) {
                        found.valued.insert(local.clone());
                    }
                }
            }
            other => {
                other.visit_rvalues(&mut |child| {
                    operands(child, params, found);
                    true
                });
            }
        }
    }
    fn block(stmts: &[Statement], params: &FxHashSet<RcLocal>, found: &mut Found) {
        for statement in stmts {
            match statement {
                Statement::If(branch) => {
                    truth(&branch.condition, params, found);
                    block(&branch.then_block.lock().0, params, found);
                    block(&branch.else_block.lock().0, params, found);
                }
                Statement::While(node) => {
                    truth(&node.condition, params, found);
                    block(&node.block.lock().0, params, found);
                }
                Statement::Repeat(node) => {
                    block(&node.block.lock().0, params, found);
                    truth(&node.condition, params, found);
                }
                Statement::NumericFor(node) => {
                    for value in [&node.initial, &node.limit, &node.step] {
                        operands(value, params, found);
                    }
                    block(&node.block.lock().0, params, found);
                }
                Statement::GenericFor(node) => {
                    for value in &node.right {
                        operands(value, params, found);
                    }
                    block(&node.block.lock().0, params, found);
                }
                other => {
                    visit_stmt_rvalues(other, &mut |value| {
                        operands(value, params, found);
                        true
                    });
                }
            }
        }
    }
    let mut found = Found { truth: FxHashSet::default(), valued: FxHashSet::default() };
    block(pattern, params, &mut found);
    let in_order = |set: &FxHashSet<RcLocal>| parameters.iter().filter(|param| set.contains(*param)).cloned().collect();
    (in_order(&found.truth), in_order(&found.valued))
}

fn seed_unify_block(t: &Target, pattern: &[Statement], candidate: &[Statement], b: &mut Bindings) {
    seed_unify_block_in(&t.ctx(), pattern, candidate, b);
}

fn seed_unify_block_in(ctx: &MatchCtx, pattern: &[Statement], candidate: &[Statement], b: &mut Bindings) {
    for (left, right) in pattern.iter().zip(candidate) {
        seed_unify_stmt(ctx, left, right, b);
    }
    if pattern.len() != candidate.len() {
        for (left, right) in pattern.iter().rev().zip(candidate.iter().rev()) {
            seed_unify_stmt(ctx, left, right, b);
        }
    }
}

const ALIGN_BUDGET: usize = 256;

fn seed_aligned(t: &Target, candidate: &[Statement]) -> Option<Bindings> {
    let no_helpers = fold::PureHelpers::default();
    let helpers = t.fold.as_deref().unwrap_or(&no_helpers);
    let ctx = MatchCtx { fold: Some(helpers), ..t.ctx() };
    let mut budget = ALIGN_BUDGET;
    if !candidate.first().is_some_and(|first| may_open_specialized_copy(t, &t.pat, first, 0)) {
        return None;
    }
    let (mut b, truths) = align_seed(t, &ctx, &t.pat, None, candidate, Bindings::default(), Vec::new(), &mut budget)?;
    solve_seed_equations(t, &mut b, helpers)?;
    for (param, truth) in truths {
        if !b.params.contains_key(&param) {
            b.truths.push(param.clone());
            let literal = if truth { Literal::Boolean(true) } else { falsy_argument(t, &param) };
            if literal == Literal::Nil {
                b.left_out.push(param.clone());
            }
            b.params.insert(param, RValue::Literal(literal));
        }
    }
    Some(b)
}

fn solve_seed_equations(t: &Target, b: &mut Bindings, helpers: &fold::PureHelpers) -> Option<()> {
    let equations = std::mem::take(&mut b.equations);
    if equations.is_empty() {
        return Some(());
    }
    let mut known = FxHashMap::default();
    let mut unknowns = Vec::new();
    for param in &t.param_order {
        match b.params.get(param) {
            Some(RValue::Literal(literal)) => {
                known.insert(param.clone(), fold::Value::of(literal)?);
            }
            Some(_) => {}
            None if equations.iter().any(|(pattern, _)| fold::reads(pattern, param) > 0) => unknowns.push(param.clone()),
            None => {}
        }
    }
    for (param, value) in fold::solve_equations(&equations, &known, &unknowns, helpers)? {
        b.params.entry(param).or_insert_with(|| RValue::Literal(value.literal()));
    }
    Some(())
}

fn call_unread_specialized_locals(stmts: &mut [Statement]) {
    fn walk(stmts: &mut [Statement], reads: &FxHashSet<RcLocal>) {
        for statement in stmts.iter_mut() {
            for block in nested_blocks(statement) {
                walk(&mut block.lock().0, reads);
            }
            let Statement::Assign(declaration) = &*statement else { continue };
            let (true, [LValue::Local(local)], [value]) = (declaration.prefix, declaration.left.as_slice(), declaration.right.as_slice()) else {
                continue;
            };
            if declaration.parallel || declaration.compound || reads.contains(local) {
                continue;
            }
            *statement = match value {
                RValue::Call(call) | RValue::Select(Select::Call(call)) => Statement::Call(call.clone()),
                RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call)) => Statement::MethodCall(call.clone()),
                _ => continue,
            };
        }
    }
    let mut reads = FxHashSet::default();
    collect_reads(stmts, &mut reads);
    walk(stmts, &reads);
}

fn fold_specialized_table_stores(stmts: &mut Vec<Statement>) {
    for statement in stmts.iter_mut() {
        for block in nested_blocks(statement) {
            fold_specialized_table_stores(&mut block.lock().0);
        }
    }
    let mut index = 0;
    while index < stmts.len() {
        let object = match &stmts[index] {
            Statement::Assign(assign)
                if assign.left.len() == 1 && assign.right.len() == 1 && matches!(assign.right[0], RValue::Table(_)) =>
            {
                match &assign.left[0] {
                    LValue::Local(object) => object.clone(),
                    _ => {
                        index += 1;
                        continue;
                    }
                }
            }
            _ => {
                index += 1;
                continue;
            }
        };
        while let Some(Statement::Assign(store)) = stmts.get(index + 1)
            && let ([LValue::Index(target)], [value]) = (store.left.as_slice(), store.right.as_slice())
            && matches!(target.left.as_ref(), RValue::Local(local) if *local == object)
            && !store.prefix
            && !target.right.has_side_effects()
            && !reads_local(&target.right, &object)
            && !reads_local(value, &object)
        {
            let Statement::Assign(declaration) = &stmts[index] else { unreachable!() };
            let RValue::Table(table) = &declaration.right[0] else { unreachable!() };
            let key = target.right.as_ref();
            if table.0.last().is_some_and(|(key, value)| key.is_none() && matches!(value, RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_)))
                || crate::ListedKeys::new(table).lists(table, key)
                || !crate::table_takes_another_key(table, key)
            {
                break;
            }
            let (key, value) = (key.clone(), value.clone());
            stmts.remove(index + 1);
            let Statement::Assign(declaration) = &mut stmts[index] else { unreachable!() };
            let RValue::Table(table) = &mut declaration.right[0] else { unreachable!() };
            table.0.push((Some(key), value));
        }
        index += 1;
    }
}

fn unfold_site_entries(pattern: &Statement, site: &Statement) -> Option<Vec<Statement>> {
    let (Statement::Assign(left), Statement::Assign(right)) = (pattern, site) else { return None };
    let ([_], [RValue::Table(pattern_table)], [LValue::Local(object)], [RValue::Table(site_table)]) =
        (left.left.as_slice(), left.right.as_slice(), right.left.as_slice(), right.right.as_slice())
    else {
        return None;
    };
    let kept = pattern_table.0.len();
    if site_table.0.len() <= kept || site_table.0[kept..].iter().any(|(key, _)| key.is_none()) {
        return None;
    }
    let mut declaration = right.clone();
    let RValue::Table(table) = &mut declaration.right[0] else { unreachable!() };
    let stores = table.0.split_off(kept);
    let mut unfolded = vec![Statement::Assign(declaration)];
    for (key, value) in stores {
        let target = crate::Index::new(RValue::Local(object.clone()), key.unwrap());
        unfolded.push(Assign::new(vec![LValue::Index(target)], vec![value]).into());
    }
    Some(unfolded)
}

fn bare_truth_test<'a>(condition: &'a RValue, params: &FxHashSet<RcLocal>) -> Option<(&'a RcLocal, bool)> {
    match condition {
        RValue::Local(local) if params.contains(local) => Some((local, true)),
        RValue::Unary(unary) if unary.operation == UnaryOperation::Not => match unary.value.as_ref() {
            RValue::Local(local) if params.contains(local) => Some((local, false)),
            _ => None,
        },
        _ => None,
    }
}

fn joined_text(value: &RValue) -> Option<Vec<u8>> {
    match value {
        RValue::Literal(Literal::String(text)) => Some(text.clone()),
        RValue::Binary(concat) if concat.operation == BinaryOperation::Concat => {
            let mut text = joined_text(&concat.left)?;
            text.extend(joined_text(&concat.right)?);
            Some(text)
        }
        _ => None,
    }
}

fn parameter_select<'a>(value: &'a RValue, params: &FxHashSet<RcLocal>) -> Option<(&'a RcLocal, bool, &'a RValue, &'a RValue)> {
    let RValue::Binary(or) = value else { return None };
    let RValue::Binary(and) = or.left.as_ref() else { return None };
    if or.operation != BinaryOperation::Or || and.operation != BinaryOperation::And {
        return None;
    }
    let (param, positive) = bare_truth_test(&and.left, params)?;
    Some((param, positive, &and.right, &or.right))
}

struct AlignRest<'a> {
    statements: &'a [Statement],
    then: Option<&'a AlignRest<'a>>,
}

#[allow(clippy::too_many_arguments)]
fn align_seed(
    t: &Target,
    ctx: &MatchCtx,
    pattern: &[Statement],
    then: Option<&AlignRest>,
    candidate: &[Statement],
    b: Bindings,
    truths: Vec<(RcLocal, bool)>,
    budget: &mut usize,
) -> Option<(Bindings, Vec<(RcLocal, bool)>)> {
    *budget = budget.checked_sub(1)?;
    let Some((head, rest)) = pattern.split_first() else {
        return match then {
            Some(next) => align_seed(t, ctx, next.statements, next.then, candidate, b, truths, budget),
            None => candidate.is_empty().then_some((b, truths)),
        };
    };
    if let Statement::Return(ret) = head
        && rest.is_empty()
        && then.is_none()
    {
        return match candidate {
            [] => Some((b, truths)),
            [Statement::Assign(store)] if ret.values.len() == 1 && store.left.len() == 1 && store.right.len() == 1 => {
                let mut b = b;
                seed_unify_values(ctx, &ret.values, &store.right, &mut b);
                Some((b, truths))
            }
            _ => None,
        };
    }
    if let Statement::If(branch) = head
        && t.params.iter().any(|param| fold::reads(&branch.condition, param) > 0)
    {
        if let Some((Statement::If(_), site_rest)) = candidate.split_first() {
            let mut aligned = b.clone();
            seed_unify_stmt(ctx, head, &candidate[0], &mut aligned);
            if let Some(found) = align_seed(t, ctx, rest, then, site_rest, aligned, truths.clone(), budget) {
                return Some(found);
            }
        }
        let after = AlignRest { statements: rest, then };
        for taken in [true, false] {
            let mut truths = truths.clone();
            if let Some((param, then_truth)) = bare_truth_test(&branch.condition, &t.params) {
                let truth = then_truth == taken;
                if truths.iter().any(|(known, value)| known == param && *value != truth) {
                    continue;
                }
                truths.push((param.clone(), truth));
            }
            let mut b = b.clone();
            if let Some((param, literal, equal_when)) = equality_test(&branch.condition, &t.params)
                && equal_when == taken
            {
                match b.params.get(param) {
                    Some(RValue::Literal(bound)) if bound != literal => continue,
                    Some(_) => {}
                    None => {
                        b.params.insert(param.clone(), RValue::Literal(literal.clone()));
                    }
                }
            }
            let arm = if taken { branch.then_block.lock().0.clone() } else { branch.else_block.lock().0.clone() };
            let next = (!sequence_has_terminal_tail(&arm)).then_some(&after);
            if let Some(found) = align_seed(t, ctx, &arm, next, candidate, b, truths, budget) {
                return Some(found);
            }
        }
        return None;
    }
    let (site, site_rest) = candidate.split_first()?;
    if let Some(unfolded) = unfold_site_entries(head, site) {
        let site_rest = unfolded.into_iter().chain(site_rest.iter().cloned()).collect::<Vec<_>>();
        let mut b = b;
        seed_unify_stmt(ctx, head, &site_rest[0], &mut b);
        return align_seed(t, ctx, rest, then, &site_rest[1..], b, truths, budget);
    }
    if !same_skeleton(head, site) {
        return None;
    }
    let mut b = b;
    seed_unify_stmt(ctx, head, site, &mut b);
    align_seed(t, ctx, rest, then, site_rest, b, truths, budget)
}

fn equality_test<'a>(condition: &'a RValue, params: &FxHashSet<RcLocal>) -> Option<(&'a RcLocal, &'a Literal, bool)> {
    let RValue::Binary(binary) = condition else { return None };
    let equal_when = match binary.operation {
        BinaryOperation::Equal => true,
        BinaryOperation::NotEqual => false,
        _ => return None,
    };
    match (binary.left.as_ref(), binary.right.as_ref()) {
        (RValue::Local(param), RValue::Literal(literal)) | (RValue::Literal(literal), RValue::Local(param))
            if params.contains(param) && *literal != Literal::Nil =>
        {
            Some((param, literal, equal_when))
        }
        _ => None,
    }
}

fn same_skeleton(pattern: &Statement, site: &Statement) -> bool {
    fn path(pattern: &RValue, site: &RValue) -> bool {
        match (pattern, site) {
            (RValue::Local(_), RValue::Local(_)) => true,
            (RValue::Global(a), RValue::Global(b)) => a == b,
            (RValue::Index(a), RValue::Index(b)) => path(&a.left, &b.left) && key(&a.right, &b.right),
            _ => false,
        }
    }
    fn key(pattern: &RValue, site: &RValue) -> bool {
        match (pattern, site) {
            (RValue::Literal(a), RValue::Literal(b)) => a == b,
            _ => true,
        }
    }
    fn place(pattern: &LValue, site: &LValue) -> bool {
        match (pattern, site) {
            (LValue::Local(_), LValue::Local(_)) => true,
            (LValue::Global(a), LValue::Global(b)) => a == b,
            (LValue::Index(a), LValue::Index(b)) => path(&a.left, &b.left) && key(&a.right, &b.right),
            _ => false,
        }
    }
    match (pattern, site) {
        (Statement::Assign(left), Statement::Assign(right)) => {
            left.prefix == right.prefix
                && left.parallel == right.parallel
                && left.left.len() == right.left.len()
                && left.right.len() == right.right.len()
                && left.left.iter().zip(&right.left).all(|(pattern, site)| place(pattern, site))
        }
        (Statement::Call(left), Statement::Call(right)) => {
            left.arguments.len() == right.arguments.len() && path(&left.value, &right.value)
        }
        (Statement::MethodCall(left), Statement::MethodCall(right)) => {
            left.method == right.method && left.arguments.len() == right.arguments.len()
        }
        (Statement::Return(left), Statement::Return(right)) => left.values.len() == right.values.len(),
        (left, right) => std::mem::discriminant(left) == std::mem::discriminant(right),
    }
}

fn may_open_specialized_copy(t: &Target, pattern: &[Statement], site: &Statement, depth: usize) -> bool {
    let Some((head, rest)) = pattern.split_first() else { return false };
    if let Statement::If(branch) = head
        && t.params.iter().any(|param| fold::reads(&branch.condition, param) > 0)
    {
        return matches!(site, Statement::If(_))
            || depth < 4
                && (may_open_specialized_copy(t, &branch.then_block.lock().0, site, depth + 1)
                    || may_open_specialized_copy(t, &branch.else_block.lock().0, site, depth + 1)
                    || may_open_specialized_copy(t, rest, site, depth + 1));
    }
    same_skeleton(head, site)
}

fn seed_unify_values(ctx: &MatchCtx, pattern: &[RValue], candidate: &[RValue], b: &mut Bindings) {
    for (left, right) in pattern.iter().zip(candidate) {
        seed_unify_value(ctx, left, right, b);
    }
}

fn seed_unify_value(ctx: &MatchCtx, pattern: &RValue, candidate: &RValue, b: &mut Bindings) {
    if unify_rvalue(ctx, pattern, candidate, b).is_ok() {
        return;
    }
    match (pattern, candidate) {
        (RValue::Binary(Binary { operation: BinaryOperation::Or, left: param, right: default, .. }), RValue::Literal(literal))
            if let (RValue::Local(param), RValue::Literal(default)) = (&**param, &**default)
                && ctx.params.contains(param)
                && literal != default
                && crate::select_value::known_truthy(candidate) =>
        {
            b.params.entry(param.clone()).or_insert_with(|| candidate.clone());
        }
        (RValue::MethodCall(pattern) | RValue::Select(Select::MethodCall(pattern)), RValue::MethodCall(candidate) | RValue::Select(Select::MethodCall(candidate)))
            if let Some(holes) = interpolation_holes(pattern, candidate) =>
        {
            let mut site_arguments = candidate.arguments.iter();
            for (argument, hole) in pattern.arguments.iter().zip(holes) {
                match hole {
                    Some(text) => {
                        if let RValue::Local(param) = argument
                            && ctx.params.contains(param)
                        {
                            b.params.entry(param.clone()).or_insert_with(|| RValue::Literal(Literal::String(text)));
                        }
                    }
                    None => {
                        let Some(site) = site_arguments.next() else { return };
                        seed_unify_value(ctx, argument, site, b);
                    }
                }
            }
        }
        (RValue::MethodCall(pattern) | RValue::Select(Select::MethodCall(pattern)), RValue::Literal(Literal::String(text))) => {
            let mut escaped = Vec::with_capacity(text.len());
            for &byte in text {
                escaped.push(byte);
                if byte == b'%' {
                    escaped.push(b'%');
                }
            }
            let site = crate::MethodCall::new(RValue::Literal(Literal::String(escaped)), "format".into(), Vec::new());
            if let Some(holes) = interpolation_holes(pattern, &site) {
                for (argument, hole) in pattern.arguments.iter().zip(holes) {
                    if let (RValue::Local(param), Some(text)) = (argument, hole)
                        && ctx.params.contains(param)
                    {
                        b.params.entry(param.clone()).or_insert_with(|| RValue::Literal(Literal::String(text)));
                    }
                }
            }
        }
        (RValue::Table(pattern), RValue::Table(candidate)) if pattern.0.len() == candidate.0.len() => {
            for ((pattern_key, pattern_value), (candidate_key, candidate_value)) in pattern.0.iter().zip(&candidate.0) {
                if pattern_key == candidate_key {
                    seed_unify_value(ctx, pattern_value, candidate_value, b);
                }
            }
        }
        (RValue::Binary(pattern), RValue::Binary(candidate)) if pattern.operation == candidate.operation => {
            seed_unify_value(ctx, &pattern.left, &candidate.left, b);
            seed_unify_value(ctx, &pattern.right, &candidate.right, b);
        }
        (RValue::Unary(pattern), RValue::Unary(candidate)) if pattern.operation == candidate.operation => {
            seed_unify_value(ctx, &pattern.value, &candidate.value, b);
        }
        (RValue::Index(pattern), RValue::Index(candidate)) => {
            seed_unify_value(ctx, &pattern.left, &candidate.left, b);
            seed_unify_value(ctx, &pattern.right, &candidate.right, b);
        }
        _ => {}
    }
}

fn seed_unify_stmt(ctx: &MatchCtx, pattern: &Statement, candidate: &Statement, b: &mut Bindings) {
    match (pattern, candidate) {
        (Statement::Assign(left), Statement::Assign(right)) => {
            if left.prefix != right.prefix || left.parallel != right.parallel {
                return;
            }
            for (pl, cl) in left.left.iter().zip(&right.left) {
                if unify_lvalue(ctx, pl, cl, b).is_err()
                    && let (LValue::Index(pattern), LValue::Index(candidate)) = (pl, cl)
                {
                    seed_unify_value(ctx, &pattern.left, &candidate.left, b);
                    seed_unify_value(ctx, &pattern.right, &candidate.right, b);
                }
            }
            seed_unify_values(ctx, &left.right, &right.right, b);
        }
        (Statement::Call(left), Statement::Call(right)) if left.same_execution(right) => {
            let _ = unify_rvalue(ctx, &left.value, &right.value, b);
            seed_unify_values(ctx, &left.arguments, &right.arguments, b);
        }
        (Statement::MethodCall(left), Statement::MethodCall(right))
            if left.method == right.method =>
        {
            let _ = unify_rvalue(ctx, &left.value, &right.value, b);
            seed_unify_values(ctx, &left.arguments, &right.arguments, b);
        }
        (Statement::If(left), Statement::If(right)) => {
            seed_unify_value(ctx, &left.condition, &right.condition, b);
            seed_unify_block_in(ctx, &left.then_block.lock().0, &right.then_block.lock().0, b);
            seed_unify_block_in(ctx, &left.else_block.lock().0, &right.else_block.lock().0, b);
        }
        (Statement::While(left), Statement::While(right)) => {
            seed_unify_value(ctx, &left.condition, &right.condition, b);
            seed_unify_block_in(ctx, &left.block.lock().0, &right.block.lock().0, b);
        }
        (Statement::Repeat(left), Statement::Repeat(right)) => {
            seed_unify_value(ctx, &left.condition, &right.condition, b);
            seed_unify_block_in(ctx, &left.block.lock().0, &right.block.lock().0, b);
        }
        (Statement::NumericFor(left), Statement::NumericFor(right)) => {
            let _ = unify_rvalue(ctx, &left.initial, &right.initial, b);
            let _ = unify_rvalue(ctx, &left.limit, &right.limit, b);
            let _ = unify_rvalue(ctx, &left.step, &right.step, b);
            let _ = unify_local(ctx, &left.counter, &right.counter, b);
            seed_unify_block_in(ctx, &left.block.lock().0, &right.block.lock().0, b);
        }
        (Statement::GenericFor(left), Statement::GenericFor(right)) => {
            for (pl, cl) in left.res_locals.iter().zip(&right.res_locals) {
                let _ = unify_local(ctx, pl, cl, b);
            }
            seed_unify_values(ctx, &left.right, &right.right, b);
            seed_unify_block_in(ctx, &left.block.lock().0, &right.block.lock().0, b);
        }
        (Statement::Return(left), Statement::Return(right)) => {
            seed_unify_values(ctx, &left.values, &right.values, b);
        }
        (Statement::Return(left), Statement::Assign(right)) if !right.prefix && left.values.len() == right.right.len() => {
            seed_unify_values(ctx, &left.values, &right.right, b);
        }
        (Statement::SetList(left), Statement::SetList(right)) => {
            let _ = unify_local(ctx, &left.object_local, &right.object_local, b);
            seed_unify_values(ctx, &left.values, &right.values, b);
            if let (Some(pl), Some(cl)) = (&left.tail, &right.tail) {
                let _ = unify_rvalue(ctx, pl, cl, b);
            }
        }
        _ => {}
    }
}

fn type_name_of_constant(call: &Call) -> Option<&'static str> {
    let (RValue::Global(callee), [RValue::Literal(constant)]) = (&*call.value, call.arguments.as_slice()) else { return None };
    if callee.0 != b"typeof" && callee.0 != b"type" {
        return None;
    }
    Some(match constant {
        Literal::Nil => "nil",
        Literal::Boolean(_) => "boolean",
        Literal::Number(_) => "number",
        Literal::String(_) => "string",
        _ => return None,
    })
}

fn type_tested_param(value: &RValue) -> Option<&RcLocal> {
    let RValue::Binary(binary) = value else { return None };
    if !matches!(binary.operation, BinaryOperation::Equal | BinaryOperation::NotEqual) {
        return None;
    }
    fn tested<'a>(call: &'a RValue, name: &RValue) -> Option<&'a RcLocal> {
        match (call, name) {
            (RValue::Call(call) | RValue::Select(Select::Call(call)), RValue::Literal(Literal::String(_))) => match (&*call.value, call.arguments.as_slice()) {
                (RValue::Global(callee), [RValue::Local(param)]) if callee.0 == b"typeof" || callee.0 == b"type" => Some(param),
                _ => None,
            },
            _ => None,
        }
    }
    tested(&binary.left, &binary.right).or_else(|| tested(&binary.right, &binary.left))
}

fn specialize_rvalue(value: &mut RValue, bindings: &FxHashMap<RcLocal, RValue>) -> bool {
    if let RValue::Local(local) = value
        && let Some(replacement) = bindings.get(local)
    {
        *value = replacement.clone();
        return true;
    }
    let mut substituted = false;
    value.visit_rvalues_mut(&mut |child| {
        substituted |= specialize_rvalue(child, bindings);
        true
    });
    let owned = std::mem::replace(value, RValue::Literal(Literal::Nil));
    *value = match owned {
        RValue::Binary(binary)
            if matches!(
                binary.operation,
                BinaryOperation::Equal | BinaryOperation::NotEqual
            ) && matches!(
                (&*binary.left, &*binary.right),
                (RValue::Literal(_), RValue::Literal(_))
            ) =>
        {
            let (RValue::Literal(left), RValue::Literal(right)) = (&*binary.left, &*binary.right)
            else {
                unreachable!()
            };
            if let Some(equal) = runtime_literal_equal(left, right) {
                RValue::Literal(Literal::Boolean(
                    if binary.operation == BinaryOperation::Equal {
                        equal
                    } else {
                        !equal
                    },
                ))
            } else {
                RValue::Binary(binary)
            }
        }
        RValue::Binary(binary)
            if matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
                && matches!(&*binary.left, RValue::Literal(_)) =>
        {
            let truthy = specialized_truth(&binary.left).unwrap();
            match binary.operation {
                BinaryOperation::And if truthy => *binary.right,
                BinaryOperation::And => *binary.left,
                BinaryOperation::Or if truthy => *binary.left,
                BinaryOperation::Or => *binary.right,
                _ => unreachable!(),
            }
        }
        RValue::Binary(binary)
            if substituted
                && matches!(binary.operation, BinaryOperation::And | BinaryOperation::Or)
                && fixed_truth(&binary.left) == Some(binary.operation == BinaryOperation::And) =>
        {
            *binary.right
        }
        RValue::MethodCall(call) if substituted && let Some(folded) = interpolated_constants(&call) => folded,
        RValue::Select(Select::MethodCall(call)) if substituted && let Some(folded) = interpolated_constants(&call) => match folded {
            RValue::MethodCall(call) => RValue::Select(Select::MethodCall(call)),
            other => other,
        },
        RValue::Binary(binary)
            if substituted && binary.operation == BinaryOperation::Or && crate::select_value::known_truthy(&binary.left) =>
        {
            *binary.left
        }
        RValue::Call(ref call) | RValue::Select(Select::Call(ref call)) if substituted && let Some(name) = type_name_of_constant(call) => {
            RValue::Literal(Literal::String(name.into()))
        }
        other @ (RValue::Binary(_) | RValue::Unary(_) | RValue::Call(_) | RValue::Select(Select::Call(_)))
            if substituted && let Some(value) = fold::evaluate(&other, &|_| None, &fold::PureHelpers::default()) =>
        {
            RValue::Literal(value.literal())
        }
        other => other.reduce(),
    };
    substituted
}

fn interpolation_holes(pattern: &crate::MethodCall, candidate: &crate::MethodCall) -> Option<Vec<Option<Vec<u8>>>> {
    let (RValue::Literal(Literal::String(text)), RValue::Literal(Literal::String(site))) = (pattern.value.as_ref(), candidate.value.as_ref()) else {
        return None;
    };
    if pattern.method != "format" || candidate.method != "format" {
        return None;
    }
    let mut parts: Vec<&[u8]> = Vec::new();
    let (mut start, mut at) = (0, 0);
    while at < text.len() {
        match (text[at], text.get(at + 1)) {
            (b'%', Some(b'*')) => {
                parts.push(&text[start..at]);
                at += 2;
                start = at;
            }
            (b'%', Some(b'%')) => at += 2,
            (b'%', _) => return None,
            _ => at += 1,
        }
    }
    parts.push(&text[start..]);
    if parts.len() != pattern.arguments.len() + 1 || !site.starts_with(parts[0]) {
        return None;
    }
    let mut holes = Vec::with_capacity(pattern.arguments.len());
    let mut cursor = parts[0].len();
    for (index, next) in parts[1..].iter().enumerate() {
        let last = index + 2 == parts.len();
        if site[cursor..].starts_with(b"%*") && (if last { site[cursor + 2..] == **next } else { site[cursor + 2..].starts_with(next) }) {
            holes.push(None);
            cursor += 2 + next.len();
            continue;
        }
        let end = if last {
            site.len().checked_sub(next.len()).filter(|&end| end >= cursor && site[end..] == **next)?
        } else {
            cursor + site[cursor..].windows(next.len().max(1)).position(|window| next.is_empty() || window == *next)?
        };
        let escaped = &site[cursor..end];
        let mut text = Vec::with_capacity(escaped.len());
        let mut index = 0;
        while index < escaped.len() {
            if escaped[index] == b'%' {
                if escaped.get(index + 1) != Some(&b'%') {
                    return None;
                }
                index += 1;
            }
            text.push(escaped[index]);
            index += 1;
        }
        holes.push(Some(text));
        cursor = end + next.len();
    }
    (cursor == site.len()).then_some(holes)
}

fn interpolated_constants(call: &crate::MethodCall) -> Option<RValue> {
    let RValue::Literal(Literal::String(text)) = call.value.as_ref() else { return None };
    if call.method != "format" || !call.arguments.iter().any(|argument| matches!(argument, RValue::Literal(Literal::String(_)))) {
        return None;
    }
    let mut folded: Vec<u8> = Vec::with_capacity(text.len());
    let mut arguments = call.arguments.iter();
    let mut kept = Vec::new();
    let mut at = 0;
    while at < text.len() {
        if text[at] != b'%' {
            folded.push(text[at]);
            at += 1;
            continue;
        }
        match text.get(at + 1) {
            Some(b'%') => folded.extend_from_slice(b"%%"),
            Some(b'*') => match arguments.next()? {
                RValue::Literal(Literal::String(constant)) => {
                    for &byte in constant {
                        folded.push(byte);
                        if byte == b'%' {
                            folded.push(b'%');
                        }
                    }
                }
                other => {
                    folded.extend_from_slice(b"%*");
                    kept.push(other.clone());
                }
            },
            _ => return None,
        }
        at += 2;
    }
    if arguments.next().is_some() {
        return None;
    }
    if kept.is_empty() {
        let mut plain = Vec::with_capacity(folded.len());
        let mut index = 0;
        while index < folded.len() {
            plain.push(folded[index]);
            index += if folded[index] == b'%' { 2 } else { 1 };
        }
        return Some(RValue::Literal(Literal::String(plain)));
    }
    let mut format = call.clone();
    format.value = Box::new(RValue::Literal(Literal::String(folded)));
    format.arguments = kept;
    Some(RValue::MethodCall(format))
}

fn runtime_literal_equal(left: &Literal, right: &Literal) -> Option<bool> {
    match (left, right) {
        (Literal::Number(left), Literal::Number(right)) => Some(left == right),
        (Literal::Nil, Literal::Nil) => Some(true),
        (Literal::Boolean(left), Literal::Boolean(right)) => Some(left == right),
        (Literal::String(left), Literal::String(right)) => Some(left == right),
        (left, right) if std::mem::discriminant(left) != std::mem::discriminant(right) => {
            Some(false)
        }
        _ => None,
    }
}

fn specialized_truth(value: &RValue) -> Option<bool> {
    match value {
        RValue::Literal(Literal::Nil) => Some(false),
        RValue::Literal(Literal::Boolean(value)) => Some(*value),
        RValue::Literal(_) => Some(true),
        _ => None,
    }
}

fn fixed_truth(value: &RValue) -> Option<bool> {
    if let Some(truth) = specialized_truth(value) {
        return Some(truth);
    }
    let RValue::Binary(binary) = value else { return None };
    let right = specialized_truth(&binary.right)?;
    match binary.operation {
        BinaryOperation::Or if right && inert(&binary.left) => Some(true),
        BinaryOperation::And if !right && inert(&binary.left) => Some(false),
        _ => None,
    }
}

fn inert(value: &RValue) -> bool {
    match value {
        RValue::Local(_) | RValue::Literal(_) => true,
        RValue::Unary(unary) => unary.operation == UnaryOperation::Not && inert(&unary.value),
        RValue::Binary(binary) => match binary.operation {
            BinaryOperation::And | BinaryOperation::Or => inert(&binary.left) && inert(&binary.right),
            BinaryOperation::Equal | BinaryOperation::NotEqual => matches!((&*binary.left, &*binary.right),
                (RValue::Local(_) | RValue::Literal(_), RValue::Literal(_)) | (RValue::Literal(_), RValue::Local(_))),
            _ => false,
        },
        _ => false,
    }
}

fn specialize_block(stmts: &mut Vec<Statement>, bindings: &FxHashMap<RcLocal, RValue>) {
    let mut output = Vec::with_capacity(stmts.len());
    for mut statement in std::mem::take(stmts) {
        let condition = match &mut statement {
            Statement::If(node) => Some(&mut node.condition),
            Statement::While(node) => Some(&mut node.condition),
            Statement::Repeat(node) => Some(&mut node.condition),
            _ => None,
        };
        match condition {
            Some(condition) => {
                if specialize_rvalue(condition, bindings) {
                    *condition = std::mem::replace(condition, RValue::Literal(Literal::Nil)).reduce_condition();
                }
            }
            None => {
                statement.visit_rvalues_mut(&mut |value| {
                    specialize_rvalue(value, bindings);
                    true
                });
            }
        }

        match &mut statement {
            Statement::If(node) => {
                specialize_block(&mut node.then_block.lock().0, bindings);
                specialize_block(&mut node.else_block.lock().0, bindings);
                if let Some(take_then) = specialized_truth(&node.condition) {
                    let selected = if take_then {
                        std::mem::take(&mut node.then_block.lock().0)
                    } else {
                        std::mem::take(&mut node.else_block.lock().0)
                    };
                    output.extend(selected);
                    if sequence_has_terminal_tail(&output) {
                        break;
                    }
                    continue;
                }
            }
            Statement::While(node) => specialize_block(&mut node.block.lock().0, bindings),
            Statement::Repeat(node) => specialize_block(&mut node.block.lock().0, bindings),
            Statement::NumericFor(node) => specialize_block(&mut node.block.lock().0, bindings),
            Statement::GenericFor(node) => specialize_block(&mut node.block.lock().0, bindings),
            _ => {}
        }

        let terminal = matches!(
            statement,
            Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
        );
        output.push(statement);
        if terminal {
            break;
        }
    }
    *stmts = output;
}

fn sequence_has_terminal_tail(stmts: &[Statement]) -> bool {
    stmts
        .iter()
        .rev()
        .find(|statement| !matches!(statement, Statement::Empty(_) | Statement::Comment(_)))
        .is_some_and(|statement| match statement {
            Statement::Return(_) | Statement::Break(_) | Statement::Continue(_) => true,
            Statement::If(node) => {
                sequence_has_terminal_tail(&node.then_block.lock().0)
                    && sequence_has_terminal_tail(&node.else_block.lock().0)
            }
            _ => false,
        })
}

fn tail_copy_falls_through(window: &[Statement], continuation: &[Statement]) -> bool {
    if continuation.is_empty() {
        return false;
    }
    let ends_with_copy = |block: &[Statement]| {
        let canonical = canon(block);
        canonical.len() >= continuation.len()
            && crate::factor_common_tails::block_alpha_eq(
                &canonical[canonical.len() - continuation.len()..],
                continuation,
            )
    };
    if !sequence_has_return_tail(window) && ends_with_copy(window) {
        return true;
    }
    match window.iter().rev().find(|s| !matches!(s, Statement::Empty(_) | Statement::Comment(_))) {
        Some(Statement::If(branch)) => {
            tail_copy_falls_through(&branch.then_block.lock().0, continuation)
                || tail_copy_falls_through(&branch.else_block.lock().0, continuation)
        }
        _ => false,
    }
}

fn sequence_has_return_tail(stmts: &[Statement]) -> bool {
    stmts
        .iter()
        .rev()
        .find(|statement| !matches!(statement, Statement::Empty(_) | Statement::Comment(_)))
        .is_some_and(|statement| match statement {
            Statement::Return(_) => true,
            Statement::If(node) => {
                sequence_has_return_tail(&node.then_block.lock().0)
                    && sequence_has_return_tail(&node.else_block.lock().0)
            }
            _ => false,
        })
}

fn has_depth_zero_loop_control(stmts: &[Statement], loop_depth: usize) -> bool {
    if loop_depth != 0 { return false; }
    stmts.iter().any(|statement| match statement {
        Statement::Break(_) | Statement::Continue(_) => true,
        Statement::If(node) => {
            has_depth_zero_loop_control(&node.then_block.lock().0, loop_depth)
                || has_depth_zero_loop_control(&node.else_block.lock().0, loop_depth)
        }
        _ => false,
    })
}

fn continuation_segments<'a>(local: &'a [Statement], outer: &[&'a [Statement]]) -> Vec<&'a [Statement]> {
    let mut result = Vec::with_capacity(outer.len() + 1);
    if !local.is_empty() { result.push(local); }
    if !sequence_has_terminal_tail(local) { result.extend_from_slice(outer); }
    result
}

fn semantic_continuation(local: &[Statement], outer: &[&[Statement]]) -> Vec<Statement> {
    continuation_segments(local, outer).into_iter().flat_map(|segment| segment.iter().cloned()).collect()
}

fn result_decl(s: &Statement) -> Option<RcLocal> {
    if let Statement::Assign(a) = s {
        if a.prefix && !a.parallel && a.left.len() == 1 {
            if let LValue::Local(r) = &a.left[0] {
                if a.right.is_empty()
                    || (a.right.len() == 1 && matches!(a.right[0], RValue::Literal(Literal::Nil)))
                {
                    return Some(r.clone());
                }
            }
        }
    }
    None
}

fn block_reads_local(stmts: &[Statement], target: &RcLocal) -> bool {
    local_queries::reads(stmts, target)
}

fn args_vec_eq(a: &[RValue], b: &[RValue]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| rvalue_exact_eq(x, y))
}

fn branch_conditions_read_any(stmts: &[Statement], params: &FxHashSet<RcLocal>) -> bool {
    stmts.iter().any(|statement| match statement {
        Statement::If(node) => {
            node.condition
                .values_read()
                .into_iter()
                .any(|local| params.contains(local))
                || branch_conditions_read_any(&node.then_block.lock().0, params)
                || branch_conditions_read_any(&node.else_block.lock().0, params)
        }
        Statement::While(node) => branch_conditions_read_any(&node.block.lock().0, params),
        Statement::Repeat(node) => branch_conditions_read_any(&node.block.lock().0, params),
        Statement::NumericFor(node) => branch_conditions_read_any(&node.block.lock().0, params),
        Statement::GenericFor(node) => branch_conditions_read_any(&node.block.lock().0, params),
        _ => false,
    })
}

fn unflag_loop_exits(window: &[Statement]) -> Option<(Vec<Statement>, FxHashSet<RcLocal>)> {
    let mut flags = FxHashSet::default();
    let block = unflag_block(window, &mut flags)?;
    Some((block, flags))
}

fn unflag_block(block: &[Statement], flags: &mut FxHashSet<RcLocal>) -> Option<Vec<Statement>> {
    let real: Vec<usize> = (0..block.len()).filter(|&k| !is_match_trivia(&block[k])).collect();
    if let [.., declaration, looped, guarded] = real[..]
        && let Statement::Assign(assign) = &block[declaration]
        && assign.prefix
        && let ([LValue::Local(flag)], [RValue::Literal(Literal::Boolean(true))]) =
            (assign.left.as_slice(), assign.right.as_slice())
        && let Statement::If(guard) = &block[guarded]
        && matches!(&guard.condition, RValue::Local(read) if read == flag)
        && guard.else_block.lock().0.is_empty()
        && count_local_reads(&guard.then_block.lock().0, flag) == 0
        && !block_writes_local(&guard.then_block.lock().0, flag)
        && let Some(exits) = return_from_loop(&block[looped], flag, None)
    {
        flags.insert(flag.clone());
        let mut out: Vec<Statement> = block[..declaration].to_vec();
        out.extend(block[declaration + 1..looped].iter().cloned());
        out.push(exits);
        out.extend(guard.then_block.lock().0.iter().cloned());
        return Some(out);
    }
    let &last = real.last()?;
    let Statement::If(branch) = &block[last] else { return None };
    let then_block = unflag_block(&branch.then_block.lock().0, flags);
    let else_block = unflag_block(&branch.else_block.lock().0, flags);
    if then_block.is_none() && else_block.is_none() {
        return None;
    }
    let rebuilt = If::new(
        branch.condition.clone(),
        Block(then_block.unwrap_or_else(|| branch.then_block.lock().0.clone())),
        Block(else_block.unwrap_or_else(|| branch.else_block.lock().0.clone())),
    );
    let mut out = block.to_vec();
    out[last] = rebuilt.into();
    Some(out)
}

fn return_from_loop(looped: &Statement, flag: &RcLocal, result: Option<&RcLocal>) -> Option<Statement> {
    fn exits(stmts: &[Statement], flag: &RcLocal, result: Option<&RcLocal>, replaced: &mut usize) -> Option<Vec<Statement>> {
        let clears_flag = |statement: &Statement| matches!(statement, Statement::Assign(assign)
            if !assign.prefix
                && matches!(assign.left.as_slice(), [LValue::Local(written)] if written == flag)
                && matches!(assign.right.as_slice(), [RValue::Literal(Literal::Boolean(false))]));
        let next_real = |from: usize| (from..stmts.len()).find(|&n| !is_match_trivia(&stmts[n]));
        let mut out = Vec::with_capacity(stmts.len());
        let mut k = 0;
        while k < stmts.len() {
            let statement = &stmts[k];
            if let Some(result) = result
                && let Statement::Assign(store) = statement
                && is_plain_local_write(store, result)
                && let Some(clear) = next_real(k + 1)
                && clears_flag(&stmts[clear])
            {
                let next = next_real(clear + 1)?;
                if !matches!(stmts[next], Statement::Break(_)) || reads_local(&store.right[0], flag) {
                    return None;
                }
                out.push(Return::new(vec![store.right[0].clone()]).into());
                *replaced += 1;
                k = next + 1;
                continue;
            }
            if clears_flag(statement) {
                let next = next_real(k + 1)?;
                if result.is_some() || !matches!(stmts[next], Statement::Break(_)) {
                    return None;
                }
                out.push(Return::new(Vec::new()).into());
                *replaced += 1;
                k = next + 1;
                continue;
            }
            match statement {
                Statement::Break(_) => return None,
                Statement::If(branch) => {
                    if reads_local(&branch.condition, flag) {
                        return None;
                    }
                    let then_block = exits(&branch.then_block.lock().0, flag, result, replaced)?;
                    let else_block = exits(&branch.else_block.lock().0, flag, result, replaced)?;
                    out.push(If::new(branch.condition.clone(), Block(then_block), Block(else_block)).into());
                }
                other => {
                    let single = std::slice::from_ref(other);
                    if count_local_reads(single, flag) > 0 || block_writes_local(single, flag) {
                        return None;
                    }
                    out.push(other.clone());
                }
            }
            k += 1;
        }
        Some(out)
    }
    let mut replaced = 0;
    let rebuilt: Statement = match looped {
        Statement::GenericFor(node) => {
            if node.right.iter().any(|value| reads_local(value, flag)) {
                return None;
            }
            let body = exits(&node.block.lock().0, flag, result, &mut replaced)?;
            Statement::GenericFor(GenericFor {
                res_locals: node.res_locals.clone(),
                right: node.right.clone(),
                block: Arc::new(Mutex::new(Block(body))),
                origin: node.origin.clone(),
            })
        }
        Statement::NumericFor(node) => {
            if [&node.initial, &node.limit, &node.step].into_iter().any(|value| reads_local(value, flag)) {
                return None;
            }
            let body = exits(&node.block.lock().0, flag, result, &mut replaced)?;
            Statement::NumericFor(Box::new(NumericFor {
                block: Arc::new(Mutex::new(Block(body))),
                initial: node.initial.clone(),
                limit: node.limit.clone(),
                step: node.step.clone(),
                counter: node.counter.clone(),
            }))
        }
        Statement::While(node) => {
            if reads_local(&node.condition, flag) {
                return None;
            }
            let body = exits(&node.block.lock().0, flag, result, &mut replaced)?;
            While::new(node.condition.clone(), Block(body)).into()
        }
        _ => return None,
    };
    (replaced > 0).then_some(rebuilt)
}

fn unflag_value_loop(
    pre: &[Statement],
    looped: &Statement,
    guard: Option<&Statement>,
    result: &RcLocal,
    flag: &RcLocal,
) -> Option<Vec<Statement>> {
    let exits = return_from_loop(looped, flag, Some(result))?;
    if block_writes_local(std::slice::from_ref(&exits), result) {
        return None;
    }
    let mut rest = Vec::new();
    if let Some(guard) = guard {
        let Statement::If(guard) = guard else { return None };
        let then_block = guard.then_block.lock();
        if !guard.else_block.lock().0.is_empty()
            || count_local_reads(&then_block.0, flag) > 0
            || block_writes_local(&then_block.0, flag)
        {
            return None;
        }
        rest.extend(then_block.0.iter().cloned());
    }
    if !block_writes_local(&rest, result) {
        rest.push(Assign::new(vec![LValue::Local(result.clone())], vec![RValue::Literal(Literal::Nil)]).into());
    }
    let mut window = Vec::with_capacity(pre.len() + 1 + rest.len());
    window.extend(pre.iter().cloned());
    window.push(exits);
    window.extend(rest);
    Some(window)
}

fn reads_local(value: &RValue, local: &RcLocal) -> bool {
    local_queries::value_reads(value, local)
}

pub(crate) fn block_writes_local(stmts: &[Statement], local: &RcLocal) -> bool {
    local_queries::writes(stmts, local)
}

fn is_void_return_guard(statement: &Statement) -> bool {
    let Statement::If(node) = statement else {
        return false;
    };
    node.else_block.lock().0.is_empty()
        && matches!(node.then_block.lock().0.last(), Some(Statement::Return(ret)) if ret.values.is_empty())
}

fn has_loop_void_return(stmts: &[Statement], inside_loop: bool) -> bool {
    stmts.iter().any(|statement| {
        (inside_loop && is_void_return_guard(statement))
            || match statement {
                Statement::If(node) => {
                    has_loop_void_return(&node.then_block.lock().0, inside_loop)
                        || has_loop_void_return(&node.else_block.lock().0, inside_loop)
                }
                Statement::While(node) => has_loop_void_return(&node.block.lock().0, true),
                Statement::Repeat(node) => has_loop_void_return(&node.block.lock().0, true),
                Statement::NumericFor(node) => has_loop_void_return(&node.block.lock().0, true),
                Statement::GenericFor(node) => has_loop_void_return(&node.block.lock().0, true),
                _ => false,
            }
    })
}

fn any_structural_target(body: &Block, copies: Option<&evidence::Copies>) -> bool {
    let structural = |g: &Function| {
        if g.is_variadic || body_unsafe(&g.body.0) {
            return false;
        }
        let (body, _) = pattern_body(&g.body.0, &g.parameters);
        let Some((kind, _, pattern)) = classify_returns(&body) else { return false };
        if pattern.is_empty() {
            return false;
        }
        let loop_exit = kind == TKind::Value && !value_leaf_shape(&pattern)
            && (loop_return_split(&pattern).is_some() || loop_exit_shape(&pattern));
        if anchor_score(&pattern, &g.parameters) + LOOP_EXIT_ANCHORS * usize::from(loop_exit) < 2
            && !g.bytecode_proto_id.is_some_and(|proto| copies.is_some_and(|copies| copies.inlined_anywhere(proto)))
        {
            return false;
        }
        match kind {
            TKind::Void => !block_has_return(&pattern)
                || has_loop_void_return(&pattern, false),
            TKind::Value => value_leaf_shape(&pattern) || loop_exit,
        }
    };
    crate::functions::any(body, |body| body.any_statement(&mut |statement| {
        matches!(statement, Statement::Assign(assign) if assign.prefix
            && matches!((assign.left.as_slice(), assign.right.as_slice()), ([LValue::Local(_)], [RValue::Closure(closure)])
                if structural(&closure.function.lock())))
    }))
}

fn pattern_body<'a>(body: &'a [Statement], parameters: &[RcLocal]) -> (std::borrow::Cow<'a, [Statement]>, Vec<RcLocal>) {
    if let Some((rest, returned)) = local_tuple_return(body, parameters) {
        return (std::borrow::Cow::Borrowed(rest), returned);
    }
    if let Some((lowered, returned)) = branch_tuple_return(body, parameters) {
        return (std::borrow::Cow::Owned(lowered), returned);
    }
    if let Some((lowered, returned)) = straight_tuple_return(body, parameters) {
        return (std::borrow::Cow::Owned(lowered), returned);
    }
    if let Some(lowered) = return_from_tail_loop(body).filter(|_| !value_leaf_shape(&canon(body))) {
        return (std::borrow::Cow::Owned(lowered), Vec::new());
    }
    if let Some(lowered) = returned_local_leaves(body) {
        return (std::borrow::Cow::Owned(lowered), Vec::new());
    }
    if let Some(lowered) = distributed_tail(body) {
        return (std::borrow::Cow::Owned(lowered), Vec::new());
    }
    (std::borrow::Cow::Borrowed(body), Vec::new())
}

fn distributed_tail(body: &[Statement]) -> Option<Vec<Statement>> {
    const MAX_TAIL_NODES: usize = 64;
    let at = body.iter().rposition(|statement| matches!(statement, Statement::If(f) if is_distributing_if(f)))?;
    let (head, rest) = body.split_at(at);
    let (branch, tail) = rest.split_first()?;
    let real = tail.iter().filter(|statement| !is_match_trivia(statement)).count();
    if real < 2
        || open_ends(tail) != Some(0)
        || block_has_return(head)
        || tail.iter().map(dbg_stmt_node_count).sum::<usize>() > MAX_TAIL_NODES
        || value_leaf_shape(&canon(body))
    {
        return None;
    }
    let mut out = head.to_vec();
    out.extend(graft_all(vec![branch.clone()], tail));
    value_leaf_shape(&canon(&out)).then_some(out)
}

fn returned_local_leaves(body: &[Statement]) -> Option<Vec<Statement>> {
    fn returning(stmts: &[Statement], result: &RcLocal) -> Option<Vec<Statement>> {
        let (last, rest) = stmts.split_last()?;
        let mut written = FxHashSet::default();
        collect_written(rest, &mut written);
        if written.contains(result) || block_reads_local(rest, result) {
            return None;
        }
        let leaf: Statement = match last {
            Statement::Assign(store)
                if !store.prefix
                    && !store.parallel
                    && !store.compound
                    && store.left.len() == 1
                    && store.right.len() == 1
                    && store.left[0].as_local() == Some(result)
                    && !reads_local(&store.right[0], result) =>
            {
                Return::new(vec![store.right[0].clone()]).into()
            }
            Statement::If(branch) if !reads_local(&branch.condition, result) => If::new(
                branch.condition.clone(),
                Block(returning(&branch.then_block.lock().0, result)?),
                Block(returning(&branch.else_block.lock().0, result)?),
            )
            .into(),
            _ => return None,
        };
        let mut out = rest.to_vec();
        out.push(leaf);
        Some(out)
    }
    let [prefix @ .., Statement::Assign(declaration), branch @ Statement::If(_), Statement::Return(ret)] = body else { return None };
    let (true, [LValue::Local(result)], []) = (declaration.prefix, declaration.left.as_slice(), declaration.right.as_slice()) else {
        return None;
    };
    if !matches!(ret.values.as_slice(), [RValue::Local(returned)] if returned == result)
        || closures_capture_any(std::slice::from_ref(branch), std::slice::from_ref(result))
    {
        return None;
    }
    let mut out = prefix.to_vec();
    out.extend(returning(std::slice::from_ref(branch), result)?);
    Some(out)
}

fn return_from_tail_loop(body: &[Statement]) -> Option<Vec<Statement>> {
    fn owns_break(stmts: &[Statement]) -> bool {
        stmts.iter().any(|statement| match statement {
            Statement::Break(_) => true,
            Statement::If(branch) => owns_break(&branch.then_block.lock().0) || owns_break(&branch.else_block.lock().0),
            _ => false,
        })
    }
    fn returning(stmts: &[Statement], ret: &Return) -> Vec<Statement> {
        stmts.iter().map(|statement| match statement {
            Statement::Break(_) => Statement::Return(ret.clone()),
            Statement::If(branch) => If::new(
                branch.condition.clone(),
                Block(returning(&branch.then_block.lock().0, ret)),
                Block(returning(&branch.else_block.lock().0, ret)),
            ).into(),
            other => other.clone(),
        }).collect()
    }
    let (Statement::Return(ret), rest) = body.split_last()? else { return None };
    let (Statement::While(node), prefix) = rest.split_last()? else { return None };
    let looped = node.block.lock();
    if !matches!(node.condition, RValue::Literal(Literal::Boolean(true)))
        || !matches!(ret.values.as_slice(), [value] if is_truncatable_return_value(value))
        || !owns_break(&looped.0)
    {
        return None;
    }
    let mut out = prefix.to_vec();
    out.push(While::new(node.condition.clone(), Block(returning(&looped.0, ret))).into());
    Some(out)
}

fn loop_exit_shape(stmts: &[Statement]) -> bool {
    if let Some(at) = stmts.iter().position(|statement| loop_body(statement).is_some() && statement_has_return(statement)) {
        let looped = loop_body(&stmts[at]).expect("a loop");
        let mut found = false;
        if block_has_return(&stmts[..at]) || !exits_once(&looped.lock().0, &mut found) || !found {
            return false;
        }
        let rest = &stmts[at + 1..];
        return if rest.iter().all(is_match_trivia) {
            matches!(&stmts[at], Statement::While(node) if matches!(node.condition, RValue::Literal(Literal::Boolean(true))))
                && !has_owned_break(&looped.lock().0)
        } else {
            loop_exit_shape(rest)
        };
    }
    let Some((last, prefix)) = stmts.split_last() else { return false };
    if block_has_return(prefix) {
        return false;
    }
    match last {
        Statement::Return(ret) => matches!(ret.values.as_slice(), [value] if is_truncatable_return_value(value)),
        Statement::If(branch) => {
            let else_block = branch.else_block.lock();
            !else_block.0.is_empty() && loop_exit_shape(&else_block.0) && loop_exit_shape(&branch.then_block.lock().0)
        }
        _ => false,
    }
}

fn loop_body(statement: &Statement) -> Option<&Arc<Mutex<Block>>> {
    match statement {
        Statement::While(node) => Some(&node.block),
        Statement::Repeat(node) => Some(&node.block),
        Statement::NumericFor(node) => Some(&node.block),
        Statement::GenericFor(node) => Some(&node.block),
        _ => None,
    }
}

fn has_owned_break(stmts: &[Statement]) -> bool {
    stmts.iter().any(|statement| match statement {
        Statement::Break(_) => true,
        Statement::If(branch) => has_owned_break(&branch.then_block.lock().0) || has_owned_break(&branch.else_block.lock().0),
        _ => false,
    })
}

fn exits_once(stmts: &[Statement], found: &mut bool) -> bool {
    stmts.iter().all(|statement| match statement {
        Statement::Return(ret) => {
            *found = true;
            ret.values.len() == 1 && is_truncatable_return_value(&ret.values[0])
        }
        Statement::If(branch) => {
            exits_once(&branch.then_block.lock().0, found) && exits_once(&branch.else_block.lock().0, found)
        }
        other => !statement_has_return(other),
    })
}

fn unify_loop_exits(t: &Target, region: &[Statement], result: &RcLocal, seed: Bindings, current_func: Option<FnPtr>) -> Option<Unified> {
    if t.loop_exit_at.is_some() || value_leaf_shape(&t.pat) || !loop_exit_shape(&t.pat) {
        return None;
    }
    [false, true].into_iter().find_map(|tested| {
        let window = exit_result_loops(region, result, tested)?;
        if canon_top_len(&window, true) != t.pat.len() || !charge_window(t, &window) || !charge_unify(t, &window) {
            return None;
        }
        let seed = Bindings { loop_exits: true, result: Some(result.clone()), ..seed.clone() };
        try_unify_seeded(t, &canon_recurse(canon_top(&window, true), true), current_func, seed)
            .filter(|unified| unified.result.as_ref() == Some(result))
    })
}

fn exit_result_loops(region: &[Statement], r: &RcLocal, tested: bool) -> Option<Vec<Statement>> {
    fn store(statement: &Statement, r: &RcLocal) -> Option<RValue> {
        let Statement::Assign(assign) = statement else { return None };
        (is_plain_local_write(assign, r) && !assign.compound).then(|| assign.right[0].clone())
    }
    fn exits(stmts: &[Statement], r: &RcLocal) -> Option<Vec<Statement>> {
        let mut out = Vec::with_capacity(stmts.len());
        let mut index = 0;
        while index < stmts.len() {
            match &stmts[index] {
                Statement::Break(_) => return None,
                Statement::If(branch) => out.push(If::new(
                    branch.condition.clone(),
                    Block(exits(&branch.then_block.lock().0, r)?),
                    Block(exits(&branch.else_block.lock().0, r)?),
                ).into()),
                statement => match (store(statement, r), stmts.get(index + 1)) {
                    (Some(value), Some(Statement::Break(_))) => {
                        out.push(Return::new(vec![value]).into());
                        index += 1;
                    }
                    _ => out.push(statement.clone()),
                },
            }
            index += 1;
        }
        Some(out)
    }
    fn flagged(stmts: &[Statement], r: &RcLocal) -> Option<Vec<Statement>> {
        let real = (0..stmts.len()).filter(|&n| !is_match_trivia(&stmts[n])).collect::<Vec<_>>();
        let (decl, looped, guard) = match real[..] {
            [.., decl, looped, guard] if loop_body(&stmts[looped]).is_some() => (decl, looped, Some(guard)),
            [.., decl, looped] if loop_body(&stmts[looped]).is_some() => (decl, looped, None),
            _ => return None,
        };
        let flag = flag_decl(&stmts[decl])?;
        if guard.is_some_and(|guard| !matches!(&stmts[guard], Statement::If(branch)
            if matches!(&branch.condition, RValue::Local(read) if *read == flag)))
        {
            return None;
        }
        unflag_value_loop(&stmts[..decl], &stmts[looped], guard.map(|guard| &stmts[guard]), r, &flag)
    }
    fn opening_exit(stmts: &[Statement]) -> Option<(usize, RValue, Return)> {
        let at = stmts.iter().position(|statement| !is_match_trivia(statement))?;
        let Statement::If(branch) = &stmts[at] else { return None };
        if !branch.else_block.lock().0.is_empty() {
            return None;
        }
        let then = branch.then_block.lock();
        let mut real = then.0.iter().filter(|statement| !is_match_trivia(statement));
        let (Some(Statement::Return(ret)), None) = (real.next(), real.next()) else { return None };
        Some((at, branch.condition.clone(), ret.clone()))
    }
    fn ending(stmts: &[Statement], r: &RcLocal, tested: bool, converted: &mut bool) -> Option<Vec<Statement>> {
        if let Some(window) = flagged(stmts, r) {
            *converted = true;
            return Some(window);
        }
        let mut out = stmts.to_vec();
        let at = out.iter().rposition(|statement| !is_match_trivia(statement))?;
        let mut tail = None;
        let replaced: Statement = match &out[at] {
            Statement::If(branch) => {
                let then_block = ending(&branch.then_block.lock().0, r, tested, converted);
                let else_block = ending(&branch.else_block.lock().0, r, tested, converted);
                If::new(
                    branch.condition.clone(),
                    Block(then_block.unwrap_or_else(|| branch.then_block.lock().0.clone())),
                    Block(else_block.unwrap_or_else(|| branch.else_block.lock().0.clone())),
                ).into()
            }
            Statement::While(node) if matches!(node.condition, RValue::Literal(Literal::Boolean(true))) => {
                let mut looped = exits(&node.block.lock().0, r)?;
                if block_writes_local(&looped, r) || block_reads_local(&looped, r) {
                    return None;
                }
                *converted = true;
                match opening_exit(&looped).filter(|_| tested) {
                    Some((exit_at, condition, ret)) => {
                        looped.remove(exit_at);
                        tail = Some(Statement::from(ret));
                        While::new(negate_canon(condition), Block(looped)).into()
                    }
                    None => While::new(node.condition.clone(), Block(looped)).into(),
                }
            }
            _ => return Some(out),
        };
        out[at] = replaced;
        out.extend(tail);
        Some(out)
    }
    let mut converted = false;
    let window = ending(region, r, tested, &mut converted)?;
    converted.then_some(window)
}

fn straight_tuple_return(body: &[Statement], parameters: &[RcLocal]) -> Option<(Vec<Statement>, Vec<RcLocal>)> {
    let (Statement::Return(ret), rest) = body.split_last()? else { return None };
    let (last, before) = ret.values.split_last()?;
    let one = is_scalar_return_value(last)
        || matches!(last, RValue::Select(Select::Call(_) | Select::MethodCall(_)) | RValue::Call(_) | RValue::MethodCall(_));
    if before.is_empty() || block_has_return(rest) || !before.iter().all(is_truncatable_return_value) || !one {
        return None;
    }
    let declared = |local: &RcLocal| {
        !parameters.contains(local)
            && rest.iter().any(|statement| {
                matches!(statement, Statement::Assign(a)
                    if a.prefix && a.left.iter().any(|l| matches!(l, LValue::Local(x) if x == local)))
            })
    };
    let mut lowered = rest.to_vec();
    let mut results: Vec<RcLocal> = Vec::with_capacity(ret.values.len());
    for value in &ret.values {
        let own = match value {
            RValue::Local(local)
                if declared(local) && !results.contains(local) && !shares_cell(rest, local) =>
            {
                Some(local.clone())
            }
            _ => None,
        };
        match own {
            Some(local) => results.push(local),
            None => {
                let result = RcLocal::default();
                let mut declaration = Assign::new(vec![LValue::Local(result.clone())], vec![value.clone()]);
                declaration.prefix = true;
                lowered.push(declaration.into());
                results.push(result);
            }
        }
    }
    (lowered.len() > rest.len()).then_some((lowered, results))
}

fn branch_tuple_return(body: &[Statement], parameters: &[RcLocal]) -> Option<(Vec<Statement>, Vec<RcLocal>)> {
    if !returns_tuples(body) {
        return None;
    }
    let tree = unguard_returns(body)?;
    let mut leaves: Vec<Vec<RValue>> = Vec::new();
    collect_return_leaves(&tree, &mut leaves);
    let arity = leaves.first()?.len();
    let fixed = |leaf: &Vec<RValue>| {
        let (last, rest) = leaf.split_last().unwrap();
        rest.iter().all(is_truncatable_return_value)
            && (is_scalar_return_value(last) || matches!(last, RValue::Select(Select::Call(_) | Select::MethodCall(_))))
    };
    if leaves.len() < 2 || arity < 2 || leaves.iter().any(|leaf| leaf.len() != arity || !fixed(leaf)) {
        return None;
    }
    let declared: Vec<RcLocal> = body
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign(assign) if assign.prefix => Some(assign.left.iter().filter_map(LValue::as_local).cloned()),
            _ => None,
        })
        .flatten()
        .filter(|local| !parameters.contains(local))
        .collect();
    let mut nested: Vec<RcLocal> = Vec::new();
    for statement in &tree {
        if let Statement::If(branch) = statement {
            branch_declarations(&branch.then_block.lock().0, &mut nested);
            branch_declarations(&branch.else_block.lock().0, &mut nested);
        }
    }
    let mut results: Vec<RcLocal> = Vec::with_capacity(arity);
    let mut fresh: Vec<RcLocal> = Vec::new();
    for slot in 0..arity {
        let mut own: Option<&RcLocal> = None;
        let mut unique = true;
        for leaf in &leaves {
            if let RValue::Local(local) = &leaf[slot]
                && (declared.contains(local) || nested.contains(local))
            {
                match own {
                    None => own = Some(local),
                    Some(other) if other != local => unique = false,
                    _ => {}
                }
            }
        }
        let shared = own.filter(|local| {
            unique
                && !results.contains(local)
                && !closures_capture_any(body, std::slice::from_ref(local))
                && leaves.iter().all(|leaf| {
                    leaf[slot + 1..].iter().all(|value| !value.values_read().iter().any(|read| *read == *local))
                })
        });
        match shared {
            Some(local) => {
                if nested.contains(local) {
                    fresh.push(local.clone());
                }
                results.push(local.clone());
            }
            None => {
                let result = RcLocal::default();
                fresh.push(result.clone());
                results.push(result);
            }
        }
    }
    let mut lowered = store_returns(&tree, &results);
    undeclare(&mut lowered, &fresh);
    let mut declarations: Vec<(usize, Vec<LValue>)> = Vec::new();
    for result in &fresh {
        let first_store = lowered.iter().position(|statement| {
            let mut written = FxHashSet::default();
            collect_written(std::slice::from_ref(statement), &mut written);
            written.contains(result)
        })?;
        match declarations.iter_mut().find(|(at, _)| *at == first_store) {
            Some((_, locals)) => locals.push(LValue::Local(result.clone())),
            None => declarations.push((first_store, vec![LValue::Local(result.clone())])),
        }
    }
    declarations.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
    for (at, locals) in declarations {
        let mut declaration = Assign::new(locals, Vec::new());
        declaration.prefix = true;
        lowered.insert(at, declaration.into());
    }
    Some((lowered, results))
}

fn branch_declarations(stmts: &[Statement], out: &mut Vec<RcLocal>) {
    for statement in stmts {
        match statement {
            Statement::Assign(assign) if assign.prefix => {
                if let [LValue::Local(local)] = assign.left.as_slice() {
                    out.push(local.clone());
                }
            }
            Statement::If(branch) => {
                branch_declarations(&branch.then_block.lock().0, out);
                branch_declarations(&branch.else_block.lock().0, out);
            }
            _ => {}
        }
    }
}

fn undeclare(stmts: &mut [Statement], locals: &[RcLocal]) {
    for statement in stmts {
        match statement {
            Statement::Assign(assign) if assign.prefix && matches!(assign.left.as_slice(), [LValue::Local(local)] if locals.contains(local)) => {
                assign.prefix = false;
            }
            Statement::If(branch) => {
                undeclare(&mut branch.then_block.lock().0, locals);
                undeclare(&mut branch.else_block.lock().0, locals);
            }
            _ => {}
        }
    }
}

fn unguard_returns(stmts: &[Statement]) -> Option<Vec<Statement>> {
    let mut out = Vec::with_capacity(stmts.len());
    for (index, statement) in stmts.iter().enumerate() {
        let rest = &stmts[index + 1..];
        let rest_is_empty = rest.iter().all(is_match_trivia);
        match statement {
            Statement::Return(ret) if ret.values.is_empty() => return None,
            Statement::Return(_) => {
                out.push(statement.clone());
                return rest_is_empty.then_some(out);
            }
            Statement::If(f) if statement_has_return(statement) => {
                let then_block = unguard_returns(&f.then_block.lock().0)?;
                let else_stmts = f.else_block.lock().0.clone();
                let else_block = if else_stmts.iter().all(is_match_trivia) && !rest_is_empty {
                    unguard_returns(rest)?
                } else if rest_is_empty {
                    unguard_returns(&else_stmts)?
                } else {
                    return None;
                };
                out.push(If::new(f.condition.clone(), Block(then_block), Block(else_block)).into());
                return Some(out);
            }
            _ if statement_has_return(statement) => return None,
            _ => out.push(statement.clone()),
        }
    }
    None
}

fn returns_tuples(stmts: &[Statement]) -> bool {
    fn fewer(stmts: &[Statement]) -> bool {
        stmts.iter().any(|statement| match statement {
            Statement::Return(ret) => ret.values.len() < 2,
            Statement::If(f) => fewer(&f.then_block.lock().0) || fewer(&f.else_block.lock().0),
            _ => false,
        })
    }
    block_has_return(stmts) && !fewer(stmts)
}

fn statement_has_return(statement: &Statement) -> bool {
    block_has_return(std::slice::from_ref(statement))
}

fn collect_return_leaves(stmts: &[Statement], out: &mut Vec<Vec<RValue>>) {
    for statement in stmts {
        match statement {
            Statement::Return(ret) => out.push(ret.values.clone()),
            Statement::If(f) => {
                collect_return_leaves(&f.then_block.lock().0, out);
                collect_return_leaves(&f.else_block.lock().0, out);
            }
            _ => {}
        }
    }
}

fn store_returns(stmts: &[Statement], results: &[RcLocal]) -> Vec<Statement> {
    let mut out = Vec::with_capacity(stmts.len() + results.len());
    for statement in stmts {
        match statement {
            Statement::Return(ret) => {
                for (result, value) in results.iter().zip(&ret.values) {
                    if !matches!(value, RValue::Local(local) if local == result) {
                        out.push(Assign::new(vec![LValue::Local(result.clone())], vec![value.clone()]).into());
                    }
                }
            }
            Statement::If(f) => out.push(
                If::new(
                    f.condition.clone(),
                    Block(store_returns(&f.then_block.lock().0, results)),
                    Block(store_returns(&f.else_block.lock().0, results)),
                )
                .into(),
            ),
            _ => out.push(statement.clone()),
        }
    }
    out
}

fn collect_targets(
    body: &Block,
    write_counts: &FxHashMap<RcLocal, usize>,
    facts: &HelperFacts,
    shown: Option<&FxHashSet<usize>>,
    orphans: &[Orphan],
    cache: &mut HelperCache,
) -> (Vec<Target>, Vec<(RcLocal, Arc<Mutex<Function>>)>) {
    let mut decls: Vec<(RcLocal, Arc<Mutex<Function>>)> = Vec::new();
    crate::functions::each_declared(body, |l, fa| {
        decls.push((l.clone(), fa.clone()));
    });

    let mut aside = Vec::new();
    let sets_aside = |func: &Arc<Mutex<Function>>| {
        shown.is_some_and(|shown| func.lock().bytecode_proto_id.is_none_or(|proto| !shown.contains(&proto)))
    };
    let mut targets = Vec::new();
    let total = decls.len() + orphans.len();
    for (f_local, func) in decls {
        if write_counts.get(&f_local).copied().unwrap_or(0) != 1 {
            deinline_reject!(RejectReason::TargetStillReferenced, f_local, "<binder>");
            continue;
        }
        if sets_aside(&func) {
            aside.push((f_local, func));
            continue;
        }
        helper_targets(&f_local, &func, facts, None, &mut targets, cache);
    }
    for orphan in orphans {
        if sets_aside(&orphan.function) {
            aside.push((orphan.binder.clone(), orphan.function.clone()));
            continue;
        }
        helper_targets(&orphan.binder, &orphan.function, facts, Some(orphan.scope), &mut targets, cache);
    }
    crate::telemetry::count("deferred_binders", aside.len() as u64);
    crate::telemetry::count("candidate_binders", (total - aside.len()) as u64);
    (targets, aside)
}

const HELPER_LIMIT: usize = 256;

struct HelperFacts {
    single_valued: std::rc::Rc<FxHashSet<RcLocal>>,
    captures: std::rc::Rc<crate::deinline_safety::CaptureSafety>,
    lines: Option<std::rc::Rc<Evidence>>,
    pure: Option<std::rc::Rc<fold::PureHelpers>>,
}

#[derive(Default)]
struct SetAside {
    helpers: Vec<(RcLocal, Arc<Mutex<Function>>)>,
    facts: Option<HelperFacts>,
    accepted: std::cell::RefCell<FxHashMap<FnPtr, bool>>,
}

impl SetAside {
    fn accepts(&self, binder: &RcLocal, g: &Function) -> bool {
        self.facts.as_ref().is_some_and(|facts| !facts.captures.reads_frames(&g.body.0) && helper_gate(binder, g, facts.lines.as_ref()).is_ok())
    }

    fn any_accepted(&self) -> bool {
        self.helpers.iter().any(|(binder, func)| self.accepts(binder, &func.lock()))
    }

    fn any_waits_for_assign_phase(&self) -> bool {
        self.helpers.iter().any(|(binder, func)| {
            let g = func.lock();
            self.facts.as_ref().is_some_and(|facts| !facts.captures.reads_frames(&g.body.0)
                && analyze_helper(binder, func, &g, &facts.single_valued, &facts.captures, facts.lines.as_ref(), facts.pure.as_ref())
                    .is_ok_and(|targets| targets.iter().any(Target::waits_for_assign_phase)))
        })
    }
}

fn set_aside_body(fp: FnPtr, function: &Function, targets: &[Target], newly: &mut Progress) -> bool {
    let Some(aside) = newly.aside.clone() else { return false };
    let Some((binder, _)) = aside.helpers.iter().find(|(_, func)| Arc::as_ptr(func) == fp) else { return false };
    let body_targets = BodyTargets::of(targets, Some(fp), newly);
    let takes_all = |target: &Target| newly.lines.as_ref().is_none_or(|lines| lines.copies(Some(fp), target.proto) == 0);
    body_targets.any_tried
        && targets.iter().zip(&body_targets.roles).any(|(target, &role)| role != Role::Out && takes_all(target))
        && *aside.accepted.borrow_mut().entry(fp).or_insert_with(|| aside.accepts(binder, function))
}

fn late_assign_phase(assign_phase: &mut bool, rounds: &mut usize, aside: &SetAside) -> bool {
    let late = !*assign_phase && aside.any_waits_for_assign_phase();
    if late {
        *assign_phase = true;
        *rounds = rounds.saturating_sub(1);
    }
    late
}

/// The prototypes of the helpers line info shows a copy of, when it tells
/// about every function: no target of another helper is tried anywhere.
/// `None` also where refusals are recorded, which takes every helper.
pub(crate) fn shown_helpers(body: &Block, chunk_orphans: &[(RcLocal, Closure)], copies: &evidence::Copies) -> Option<FxHashSet<usize>> {
    fn orphans_known(orphans: &[(RcLocal, Closure)]) -> bool {
        orphans.iter().all(|(_, orphan)| all_known(&orphan.function.0.lock()))
    }
    fn all_known(function: &Function) -> bool {
        function.bytecode_proto_id.is_some()
            && orphans_known(&function.orphans)
            && !function.body.any_statement(&mut |statement| {
                let mut unknown = false;
                statement.traverse_rvalues_ref(&mut |value| {
                    if let RValue::Closure(closure) = value {
                        unknown |= !all_known(&closure.function.0.lock());
                    }
                });
                unknown
            })
    }
    if recorded()
        || crate::functions::any_function(body, |_, function| function.bytecode_proto_id.is_none() || !orphans_known(&function.orphans))
        || !orphans_known(chunk_orphans)
    {
        return None;
    }
    let mut shown: FxHashSet<u32> = copies.copies.keys().chain(&copies.present).chain(copies.nested_copies.keys()).map(|&(_, helper)| helper).collect();
    shown.extend(copies.nested.iter().flat_map(|&(_, outer, inner)| [outer, inner]));
    Some(shown.into_iter().map(|helper| helper as usize).collect())
}

/// Whether what the de-inliners refuse is recorded.
pub(crate) fn recorded() -> bool {
    crate::reconstruction_stats::active()
}

/// Whether `body` declares one of `helpers` (`local f = function`).
pub(crate) fn declares_any(body: &Block, helpers: &FxHashSet<usize>) -> bool {
    !helpers.is_empty() && body.any_statement(&mut |statement| {
        matches!(statement, Statement::Assign(assign) if assign.prefix
            && matches!((assign.left.as_slice(), assign.right.as_slice()), ([LValue::Local(_)], [RValue::Closure(closure)])
                if closure.function.lock().bytecode_proto_id.is_some_and(|proto| helpers.contains(&proto))))
    })
}

#[derive(Default)]
struct Tidy {
    snapshots: bool,
    imports: bool,
    stores: bool,
}

impl Tidy {
    fn of(body: &Block, literal_numbers: bool) -> Self {
        let mut tidy = Self::default();
        crate::functions::each_ref(body, |body| tidy.block(&body.0, literal_numbers));
        tidy
    }

    fn block(&mut self, stmts: &[Statement], literal_numbers: bool) {
        for (at, statement) in stmts.iter().enumerate() {
            if let Statement::Assign(assign) = statement
                && assign.prefix
                && let ([LValue::Local(local)], [value]) = (assign.left.as_slice(), assign.right.as_slice())
            {
                match value {
                    RValue::Local(source) => self.snapshots |= snapshot_declaration(assign, local, source),
                    RValue::Closure(_) => self.snapshots |= leading_scalar_snapshot(&stmts[at..]).is_some(),
                    RValue::Table(_) => {
                        self.stores |= matches!(stmts.get(at + 1), Some(Statement::Assign(store)) if matches!(store.left.as_slice(),
                            [LValue::Index(index)] if matches!(&*index.left, RValue::Local(base) if base == local)));
                    }
                    _ => {
                        self.imports |= literal_numbers
                            && crate::deinline_safety::library_import(value)
                            && stmts[at + 1..].iter().find(|next| !matches!(next, Statement::Comment(_) | Statement::Empty(_)))
                                .is_some_and(|next| next.any_local_read(&mut |read| read == local));
                    }
                }
            }
            crate::functions::child_blocks(statement, &mut |child| self.block(&child.0, literal_numbers));
        }
    }
}

fn stable_snapshot(stmts: &[Statement], captures: &crate::deinline_safety::CaptureSafety) -> bool {
    stmts.iter().enumerate().any(|(at, statement)| {
        let own = match statement {
            Statement::Assign(assign) => match (assign.left.as_slice(), assign.right.as_slice()) {
                ([LValue::Local(snapshot)], [RValue::Local(source)]) => {
                    captures.uncaptured(snapshot) && !captures.uncaptured(source) && captures.never_reassigned(source)
                        && snapshot_declaration(assign, snapshot, source)
                }
                ([LValue::Local(snapshot)], [RValue::Closure(_)]) => {
                    captures.uncaptured(snapshot) && captures.never_reassigned(snapshot)
                        && leading_scalar_snapshot(&stmts[at..]).is_some()
                }
                _ => false,
            },
            _ => false,
        };
        own || nested_blocks(statement).iter().any(|block| stable_snapshot(&block.lock().0, captures))
    })
}

fn snapshot_declaration(assign: &Assign, snapshot: &RcLocal, source: &RcLocal) -> bool {
    let named = snapshot.0.0.lock().0.is_some();
    !(!assign.prefix || assign.parallel || assign.compound || snapshot == source
        || snapshot.preserve_binding()
        || (named && !crate::inline_temps::is_generated_temp(snapshot)))
}

fn helper_targets(
    f_local: &RcLocal,
    func: &Arc<Mutex<Function>>,
    facts: &HelperFacts,
    orphan: Option<Option<FnPtr>>,
    targets: &mut Vec<Target>,
    cache: &mut HelperCache,
) {
    let HelperFacts { single_valued, captures, lines, pure } = facts;
    let g = func.lock();
    let key = (Arc::as_ptr(func), f_local.stable_id());
    let mut found = cache.targets.remove(&key);
    let entry = match cache.helpers.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry)
            if found.is_some() || !matches!(entry.get().analysis, HelperAnalysis::Accepted) => entry.into_mut(),
        entry => {
            let mut functions = vec![Arc::as_ptr(func)];
            functions_within(&g.body.0, &mut functions);
            let analysis = analyze_helper(f_local, func, &g, single_valued, captures, lines.as_ref(), pure.as_ref());
            let (analysis, fresh) = match analysis {
                Ok(fresh) => (HelperAnalysis::Accepted, Some(fresh)),
                Err(refusal) => (refusal, None),
            };
            if let Some(earlier) = cache.earlier.get(&key)
                && fresh.as_ref().is_none_or(|fresh| {
                    earlier.len() == fresh.len()
                        && earlier.iter().zip(fresh).all(|(a, b)| crate::factor_common_tails::block_alpha_eq(&a.pat, &b.pat))
                })
            {
                cache.earlier.remove(&key);
            }
            found = fresh;
            let helper = CachedHelper { functions, analysis };
            match entry {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    entry.insert(helper);
                    entry.into_mut()
                }
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(helper),
            }
        }
    };
    match entry.analysis {
        HelperAnalysis::Refused(reason) => deinline_reject!(reason, f_local, g.name.as_deref().unwrap_or("<anon>")),
        _ if captures.reads_frames(&g.body.0) => {
            deinline_reject!(RejectReason::UnsafeBody, f_local, g.name.as_deref().unwrap_or("<anon>"))
        }
        HelperAnalysis::RefusedLater(reason) => deinline_reject!(reason, f_local, g.name.as_deref().unwrap_or("<anon>")),
        HelperAnalysis::Accepted => {
            crate::telemetry::count("accepted_helpers", 1);
            crate::call_origins::register_callee(f_local.stable_id(), g.bytecode_proto_id);
            crate::reconstruction_stats::accept_helper(f_local.stable_id());
            let earlier = cache.earlier.remove(&key).unwrap_or_default();
            for mut target in found.unwrap_or_default().into_iter().chain(earlier) {
                target.captures = captures.clone();
                target.leading = Default::default();
                target.free_cells = Default::default();
                target.orphan = orphan;
                targets.push(target);
            }
        }
    }
}

#[derive(Default)]
struct HelperCache {
    helpers: FxHashMap<(FnPtr, u64), CachedHelper>,
    targets: FxHashMap<(FnPtr, u64), Vec<Target>>,
    earlier: FxHashMap<(FnPtr, u64), Vec<Target>>,
}

struct CachedHelper {
    functions: Vec<FnPtr>,
    analysis: HelperAnalysis,
}

#[derive(Clone, Copy)]
enum HelperAnalysis {
    Refused(RejectReason),
    RefusedLater(RejectReason),
    Accepted,
}

impl HelperCache {
    fn forget_rewritten(&mut self, bodies: &FxHashSet<Option<FnPtr>>) {
        if bodies.iter().all(Option::is_none) {
            return;
        }
        self.helpers.retain(|_, helper| !helper.functions.iter().any(|function| bodies.contains(&Some(*function))));
    }

    fn keep_targets(&mut self, targets: Vec<Target>) {
        self.targets.clear();
        let mut rewritten: FxHashMap<(FnPtr, u64), Vec<Target>> = FxHashMap::default();
        for mut target in targets {
            let key = (target.func_ptr, target.f_local.stable_id());
            if target.earlier_body {
                self.earlier.entry(key).or_default().push(target);
            } else if self.helpers.contains_key(&key) {
                self.targets.entry(key).or_default().push(target);
            } else if !self.earlier.contains_key(&key) {
                target.earlier_body = true;
                rewritten.entry(key).or_default().push(target);
            }
        }
        for (key, targets) in rewritten {
            if targets.first().is_some_and(|target| target.hosted.is_some()) && !self.earlier.contains_key(&key) {
                self.earlier.insert(key, targets);
            }
        }
    }
}

fn functions_within(stmts: &[Statement], out: &mut Vec<FnPtr>) {
    for statement in stmts {
        statement.traverse_rvalues_ref(&mut |value| {
            if let RValue::Closure(closure) = value {
                out.push(Arc::as_ptr(&closure.function.0));
                functions_within(&closure.function.0.lock().body.0, out);
            }
        });
        match statement {
            Statement::If(branch) => {
                functions_within(&branch.then_block.lock().0, out);
                functions_within(&branch.else_block.lock().0, out);
            }
            Statement::While(node) => functions_within(&node.block.lock().0, out),
            Statement::Repeat(node) => functions_within(&node.block.lock().0, out),
            Statement::NumericFor(node) => functions_within(&node.block.lock().0, out),
            Statement::GenericFor(node) => functions_within(&node.block.lock().0, out),
            _ => {}
        }
    }
}

struct Gated<'a> {
    body: std::borrow::Cow<'a, [Statement]>,
    returns: Vec<RcLocal>,
    kind: TKind,
    falls_off: bool,
    pat: Vec<Statement>,
    cps_loop_return: bool,
    loop_exit_at: Option<usize>,
    evidence: bool,
    inlined: bool,
}

fn helper_gate<'a>(f_local: &RcLocal, g: &'a Function, lines: Option<&std::rc::Rc<Evidence>>) -> Result<Gated<'a>, HelperAnalysis> {
    if g.is_variadic {
        return Err(HelperAnalysis::Refused(RejectReason::Variadic));
    }
    if body_unsafe(&g.body.0) {
        return Err(HelperAnalysis::Refused(RejectReason::UnsafeBody));
    }
    let (mut body, returns) = pattern_body(&g.body.0, &g.parameters);
    let classified = match classify_returns(&body) {
        Some(classified) => Some(classified),
        None => first_values_returned(&body).and_then(|truncated| {
            let classified = classify_returns(&truncated)?;
            body = std::borrow::Cow::Owned(truncated);
            Some(classified)
        }),
    };
    let (kind, falls_off, pat) = match classified {
        Some(classified) => classified,
        None => {
            return Err(HelperAnalysis::RefusedLater(RejectReason::UnsupportedReturnShape));
        }
    };
    if !crate::deinline_safety::CaptureSafety::helper_within_shape_budget(&g.body) {
        return Err(HelperAnalysis::RefusedLater(RejectReason::ShapeBudget));
    }
    if pat.is_empty() {
        return Err(HelperAnalysis::RefusedLater(RejectReason::EmptyPattern));
    }
    let cps_loop_return = kind == TKind::Void && has_loop_void_return(&pat, false);
    let loop_exit_at = (kind == TKind::Value && !value_leaf_shape(&pat))
        .then(|| loop_return_split(&pat))
        .flatten();
    match kind {
        TKind::Void => {
            if block_has_return(&pat) && !cps_loop_return {
                return Err(HelperAnalysis::RefusedLater(RejectReason::UnsupportedReturnShape));
            }
        }
        TKind::Value => {
            if !value_leaf_shape(&pat) && loop_exit_at.is_none() && !loop_exit_shape(&pat) {
                return Err(HelperAnalysis::RefusedLater(RejectReason::UnsupportedReturnShape));
            }
        }
    }
    if crate::env_flag!("DEINLINE_ANCHOR_TRACE") {
        let a = anchor_score(&pat, &g.parameters);
        let nc: usize = pat.iter().map(crate::deinline::dbg_stmt_node_count).sum();
        let nm = g.name.as_deref().unwrap_or("<none>");
        eprintln!(
            "ANCHORTRACE\tanchors={}\tstmts={}\tnodes={}\tkind={:?}\tname={}\tlocal={}\tcps={}",
            a,
            pat.len(),
            nc,
            match kind {
                TKind::Void => "Void",
                TKind::Value => "Value",
            },
            nm,
            f_local,
            cps_loop_return,
        );
    }
    let inlined = g.bytecode_proto_id.is_some_and(|proto| lines.is_some_and(|lines| lines.copies.inlined_anywhere(proto)));
    let exits_loop = loop_exit_at.is_some() || kind == TKind::Value && !value_leaf_shape(&pat);
    let evidence = anchor_score(&pat, &g.parameters) + LOOP_EXIT_ANCHORS * usize::from(exits_loop) < 2;
    if evidence && !inlined {
        return Err(HelperAnalysis::RefusedLater(RejectReason::LowAnchorScore));
    }
    Ok(Gated { body, returns, kind, falls_off, pat, cps_loop_return, loop_exit_at, evidence, inlined })
}

fn analyze_helper(
    f_local: &RcLocal,
    func: &Arc<Mutex<Function>>,
    g: &Function,
    single_valued: &FxHashSet<RcLocal>,
    captures: &std::rc::Rc<crate::deinline_safety::CaptureSafety>,
    lines: Option<&std::rc::Rc<Evidence>>,
    pure: Option<&std::rc::Rc<fold::PureHelpers>>,
) -> Result<Vec<Target>, HelperAnalysis> {
    let f_local = f_local.clone();
    let Gated { body, returns, kind, falls_off, pat, cps_loop_return, loop_exit_at, evidence, inlined } = helper_gate(&f_local, g, lines)?;
    let mut body_written: FxHashSet<RcLocal> = FxHashSet::default();
    collect_written(&g.body.0, &mut body_written);
    let written_params: Vec<RcLocal> = g
        .parameters
        .iter()
        .filter(|p| body_written.contains(*p))
        .cloned()
        .collect();
    let params: FxHashSet<RcLocal> = g
        .parameters
        .iter()
        .filter(|p| !body_written.contains(*p))
        .cloned()
        .collect();
    let mut body_reads: FxHashSet<RcLocal> = FxHashSet::default();
    collect_reads(&g.body.0, &mut body_reads);
    let unread: FxHashSet<RcLocal> = g
        .parameters
        .iter()
        .filter(|p| !body_reads.contains(*p))
        .cloned()
        .collect();
    // union, region-write arg-safety, RESULT identity + never-read, callee-temp
    let (value_anchor, prefix_len) = value_anchor_of(kind, &pat, loop_exit_at);
    let mut leaves = Vec::new();
    if kind == TKind::Value && loop_exit_at.is_none() && value_leaf_shape(&pat) {
        value_leaves(&pat, &mut leaves);
    }
    let returned_param = |leaf: &RValue| match leaf {
        RValue::Local(local) if params.contains(local) => Some(local.clone()),
        _ => None,
    };
    let identity_params: Vec<RcLocal> =
        g.parameters.iter().filter(|p| leaves.iter().filter_map(returned_param).any(|l| l == **p)).cloned().collect();
    let returns_parameter = match leaves.split_first() {
        Some((RValue::Local(param), rest))
            if g.parameters.contains(param) && rest.iter().all(|leaf| matches!(leaf, RValue::Local(other) if other == param)) =>
        {
            Some(param.clone())
        }
        _ => None,
    };
    let discard = (kind == TKind::Value && loop_exit_at.is_none() && returns.is_empty())
        .then(|| discard_body(&body))
        .flatten()
        .map(|raw| (canon(&raw), raw))
        .filter(|(pattern, _)| !pattern.is_empty() && !block_has_return(pattern))
        .map(|(pattern, raw)| {
            let below_floor = anchor_score(&pattern, &g.parameters) < 2;
            (pattern, raw, below_floor)
        })
        .filter(|&(_, _, below_floor)| !below_floor || inlined);
    let common = TargetCommon {
        f_local: &f_local,
        func_ptr: Arc::as_ptr(&func),
        parameters: &g.parameters,
        params: &params,
        written_params: &written_params,
        unread: &unread,
        captures: &captures,
        proto: g.bytecode_proto_id,
        lines,
        own_lines: g.source_lines,
    };
    let mut target = common.target(kind, pat, &body);
    target.evidence = evidence;
    target.value_anchor = value_anchor;
    target.prefix_len = prefix_len;
    target.falls_off = falls_off;
    target.cps_loop_return = cps_loop_return;
    target.loop_exit_at = loop_exit_at;
    target.returns = returns;
    target.identity_params = identity_params;
    target.single_valued = single_valued.contains(&f_local);
    target.hosted = hosted_pattern(&target);
    let returns_cell = match leaves.split_first() {
        Some((RValue::Local(cell), rest))
            if !g.parameters.contains(cell)
                && !target.locals.contains(cell)
                && rest.iter().all(|leaf| matches!(leaf, RValue::Local(other) if other == cell)) =>
        {
            Some(cell.clone())
        }
        _ => None,
    };
    let discard_target = discard.map(|(pattern, raw, below_floor)| Target {
        discarded: true,
        returns_parameter,
        returns_cell,
        single_valued: target.single_valued,
        evidence: evidence || below_floor,
        ..common.target(TKind::Void, pattern, &raw)
    });
    let variants = specialization_variants(&target, &common, &body);
    let hosted_twin = (!evidence && inlined)
        .then(|| {
            let mut twin = common.target(kind, target.pat.clone(), &body);
            twin.evidence = true;
            twin.hosted_only = true;
            twin.single_valued = target.single_valued;
            twin.hosted = hosted_pattern(&twin);
            twin
        })
        .filter(|twin| twin.hosted.is_some());
    let select_twin = (kind == TKind::Value && loop_exit_at.is_none())
        .then(|| select_return(&target.pat, &params))
        .flatten()
        .map(|(pattern, truthy)| {
            let (value_anchor, prefix_len) = value_anchor_of(kind, &pattern, None);
            let mut twin = common.target(kind, pattern, &body);
            twin.value_anchor = value_anchor;
            twin.prefix_len = prefix_len;
            twin.single_valued = target.single_valued;
            twin.evidence = target.evidence;
            twin.hosted_only = twin.pat.len() == 1;
            twin.select_truthy = truthy;
            twin.hosted = hosted_pattern(&twin);
            twin
        })
        .filter(|twin| !twin.hosted_only || twin.hosted.is_some());
    let folded = g.bytecode_proto_id.is_some_and(|proto| lines.is_some_and(|lines| lines.copies.constants_in_copies_anywhere(proto)));
    let fold_twin = pure.and_then(|pure| fold_variant(&target, &common, &body, pure, folded));
    let mut found = vec![target];
    found.extend(discard_target);
    found.extend(variants);
    found.extend(hosted_twin);
    found.extend(select_twin);
    found.extend(fold_twin);
    Ok(found)
}

fn fold_variant(t: &Target, common: &TargetCommon, raw: &[Statement], pure: &std::rc::Rc<fold::PureHelpers>, folded: bool) -> Option<Target> {
    if t.loop_exit_at.is_some() || t.cps_loop_return {
        return None;
    }
    let mut roots = Vec::new();
    if t.kind == TKind::Value {
        value_leaves(&t.pat, &mut roots);
    }
    fn folds(value: &RValue, t: &Target, pure: &fold::PureHelpers, roots: &[RValue], folded: bool) -> bool {
        if matches!(value, RValue::Closure(_)) {
            return false;
        }
        let is_param = |local: &RcLocal| t.params.contains(local);
        let site = (folded || text_concat(value))
            && !matches!(value, RValue::Literal(_) | RValue::Local(_))
            && fold::foldable(value, &is_param, pure)
            && t.params.iter().any(|param| fold::reads(value, param) > 0)
            && !roots.iter().any(|root| rvalue_exact_eq(root, value));
        site || parameter_select(value, &t.params).is_some() || !value.visit_rvalues(&mut |child| !folds(child, t, pure, roots, folded))
    }
    fn block_folds(stmts: &[Statement], t: &Target, pure: &fold::PureHelpers, roots: &[RValue], folded: bool) -> bool {
        stmts.iter().any(|statement| {
            !visit_stmt_rvalues(statement, &mut |value| !folds(value, t, pure, roots, folded))
                || nested_blocks(statement).iter().any(|block| block_folds(&block.lock().0, t, pure, roots, folded))
        })
    }
    if !block_folds(&t.pat, t, pure, &roots, folded) {
        return None;
    }
    let folds_truth = block_folds(&t.pat, t, pure, &roots, false);
    let mut variant = common.target(t.kind, t.pat.clone(), raw);
    variant.value_anchor = t.value_anchor;
    variant.prefix_len = t.prefix_len;
    variant.falls_off = t.falls_off;
    variant.returns = t.returns.clone();
    variant.identity_params = t.identity_params.clone();
    variant.single_valued = t.single_valued;
    variant.specializable = false;
    variant.truth_params = Vec::new();
    variant.optional_params = Vec::new();
    variant.evidence = true;
    variant.fold = Some(pure.clone());
    variant.folds_truth = folds_truth;
    variant.fold_roots = roots;
    variant.hosted = hosted_pattern(&variant);
    Some(variant)
}

fn text_concat(value: &RValue) -> bool {
    matches!(value, RValue::Binary(binary)
        if binary.operation == BinaryOperation::Concat
            && [&binary.left, &binary.right].iter().any(|side| matches!(side.as_ref(), RValue::Literal(Literal::String(text)) if !text.is_empty())))
}

fn value_anchor_of(kind: TKind, pat: &[Statement], loop_exit_at: Option<usize>) -> (ValueAnchor, usize) {
    if kind == TKind::Value && pat.len() >= 2 && loop_exit_at.is_none() {
        let k = pat.len() - 1;
        if !narrow_prefix_only() || narrow_prefix(pat) {
            return (ValueAnchor::AtPrefix, k);
        }
    }
    (ValueAnchor::AtResultDecl, 0)
}

fn narrow_prefix(pat: &[Statement]) -> bool {
    const MAX_PREFIX: usize = 4;
    let k = pat.len().saturating_sub(1);
    (1..=MAX_PREFIX).contains(&k)
        && pat[..k].iter().all(|s| matches!(s, Statement::Assign(_) | Statement::Call(_) | Statement::MethodCall(_)))
}

fn narrow_prefix_only() -> bool {
    crate::env_flag!("MEDAL_DEINLINE_LEGACY_VALUE")
}

fn specialization_variants(t: &Target, common: &TargetCommon, raw: &[Statement]) -> Vec<Target> {
    let inlined = common.proto.is_some_and(|proto| common.lines.is_some_and(|lines| lines.copies.inlined_anywhere(proto)));
    if t.truth_params.is_empty()
        || t.truth_params.len() > MAX_TRUTH_PARAMS
        || t.loop_exit_at.is_some()
        || t.cps_loop_return
        || !t.returns.is_empty()
    {
        return Vec::new();
    }
    let mut variants = Vec::new();
    for param in &t.truth_params {
        let specialize = |truth: InferredTruth| {
            let mut specialized = canon(&t.pat);
            specialize_block(&mut specialized, &FxHashMap::from_iter([(param.clone(), RValue::Literal(truth.literal()))]));
            canon(&specialized)
        };
        let falsy = if t.optional_params.contains(param) {
            InferredTruth::Nil
        } else if omittable(t, param)
            && crate::factor_common_tails::block_alpha_eq(&specialize(InferredTruth::False), &specialize(InferredTruth::Nil))
        {
            InferredTruth::Omitted
        } else {
            InferredTruth::False
        };
        let mut shapes: Vec<(InferredTruth, Vec<Statement>, bool)> = Vec::new();
        for truth in [InferredTruth::True, falsy] {
            let specialized = specialize(truth);
            let changed = match t.kind {
                TKind::Value => specialized.len() != t.pat.len() && value_leaf_shape(&specialized),
                TKind::Void => specialized.len() > t.pat.len() && !block_has_return(&specialized),
            };
            if changed {
                let below_floor = anchor_score(&specialized, &t.param_order) < 2;
                if !below_floor || inlined {
                    shapes.push((truth, specialized, below_floor));
                }
            }
        }
        if let [(_, a, _), (_, b, _)] = shapes.as_slice()
            && crate::factor_common_tails::block_alpha_eq(a, b)
        {
            continue;
        }
        for (truth, pattern, below_floor) in shapes {
            let (value_anchor, prefix_len) = value_anchor_of(t.kind, &pattern, None);
            let mut variant = common.target(t.kind, pattern, raw);
            variant.value_anchor = value_anchor;
            variant.prefix_len = prefix_len;
            variant.falls_off = t.falls_off;
            variant.single_valued = t.single_valued;
            variant.specializable = false;
            variant.truth_params = Vec::new();
            variant.optional_params = Vec::new();
            variant.inferred = Some((param.clone(), truth));
            variant.evidence = t.evidence || below_floor;
            variants.push(variant);
        }
    }
    variants
}

struct TargetCommon<'a> {
    f_local: &'a RcLocal,
    func_ptr: FnPtr,
    parameters: &'a [RcLocal],
    params: &'a FxHashSet<RcLocal>,
    written_params: &'a [RcLocal],
    unread: &'a FxHashSet<RcLocal>,
    captures: &'a std::rc::Rc<crate::deinline_safety::CaptureSafety>,
    proto: Option<usize>,
    lines: Option<&'a std::rc::Rc<Evidence>>,
    own_lines: crate::source_lines::SourceLines,
}

impl TargetCommon<'_> {
    fn target(&self, kind: TKind, pat: Vec<Statement>, raw: &[Statement]) -> Target {
        let params = self.params;
        let reshaped = branch_conditions_read_any(&pat, params)
            || (kind == TKind::Void && specializable_leading_concat(&pat, params, self.captures));
        let (foldable, head_folds) = foldable_statements(&pat, params);
        let head_folds = head_folds && self.lines.zip(self.proto).is_none_or(|(lines, proto)| {
            lines.copies.new_numbers_in_copies(proto, &pattern_numbers(&pat))
        });
        let specializable = reshaped || head_folds;
        let (truth_params, optional_params) = truth_tested_params(&pat, params, self.parameters);
        let specialized_floor = if reshaped || !truth_params.is_empty() { 0 } else { pat.len() - foldable };
        let mut locals: FxHashSet<RcLocal> = FxHashSet::default();
        collect_declared_locals(&pat, &mut locals);
        for p in params {
            locals.remove(p);
        }
        locals.extend(self.written_params.iter().cloned());
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let pat0_anchor_key = stmt_anchor_key(&pat[0]);
        let pat_nodes = pat.iter().map(dbg_stmt_node_count).sum();
        let private_closures = private_closures(&pat);
        Target {
            f_local: self.f_local.clone(),
            func_ptr: self.func_ptr,
            kind,
            pat_raw_len: raw.len(),
            pat_spine_len: tail_spine_len(raw),
            pat_nodes,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params: params.clone(),
            locals,
            param_order: self.parameters.to_vec(),
            written_params: self.written_params.to_vec(),
            unread: self.unread.clone(),
            leading: Default::default(),
            free_cells: Default::default(),
            specializable,
            specialized_floor,
            truth_params,
            type_tested: Default::default(),
            optional_params,
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures,
            orphan: None,
            earlier_body: false,
            proto: self.proto,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: self.lines.cloned(),
            own_lines: self.own_lines,
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: self.captures.clone(),
            search: Default::default(),
        }
    }
}

fn private_closures(pattern: &[Statement]) -> FxHashSet<RcLocal> {
    fn walk(stmts: &[Statement], literals: &mut FxHashMap<RcLocal, usize>, declared: &mut FxHashMap<RcLocal, usize>) {
        for statement in stmts {
            if let Statement::Assign(assign) = statement
                && let [LValue::Local(local)] = assign.left.as_slice()
            {
                match assign.right.as_slice() {
                    [RValue::Closure(closure)] if closure.function.0.lock().closure_constant.is_some() => {
                        *literals.entry(local.clone()).or_default() += 1;
                    }
                    [] if assign.prefix => *declared.entry(local.clone()).or_default() += 1,
                    _ => {}
                }
            }
            match statement {
                Statement::If(branch) => {
                    walk(&branch.then_block.lock().0, literals, declared);
                    walk(&branch.else_block.lock().0, literals, declared);
                }
                Statement::While(node) => walk(&node.block.lock().0, literals, declared),
                Statement::Repeat(node) => walk(&node.block.lock().0, literals, declared),
                Statement::NumericFor(node) => walk(&node.block.lock().0, literals, declared),
                Statement::GenericFor(node) => walk(&node.block.lock().0, literals, declared),
                _ => {}
            }
        }
    }
    let mut found = FxHashSet::default();
    let (mut literals, mut declared) = (FxHashMap::default(), FxHashMap::default());
    walk(pattern, &mut literals, &mut declared);
    if literals.is_empty() {
        return found;
    }
    let mut writes = FxHashMap::default();
    crate::expr_deinline::collect_write_counts(pattern, &mut writes);
    for (binder, assigned) in literals {
        let declarations = declared.get(&binder).copied().unwrap_or(0);
        if assigned != 1 || declarations > 1 || writes.get(&binder).copied() != Some(1 + declarations) {
            continue;
        }
        let (mut calls, mut captures) = (0, 0);
        count_callee_reads(pattern, &binder, &mut calls, &mut captures);
        if captures <= 1 && count_local_reads(pattern, &binder) == calls + captures {
            found.insert(binder);
        }
    }
    found
}

fn count_callee_reads(stmts: &[Statement], local: &RcLocal, calls: &mut usize, captures: &mut usize) {
    fn value(value: &RValue, local: &RcLocal, calls: &mut usize, captures: &mut usize) {
        match value {
            RValue::Call(call) | RValue::Select(Select::Call(call))
                if matches!(call.value.as_ref(), RValue::Local(callee) if callee == local) =>
            {
                *calls += 1;
            }
            RValue::Closure(closure) => {
                *captures += closure.upvalues.iter().filter(|upvalue| matches!(upvalue, Upvalue::Copy(l) | Upvalue::Ref(l) if l == local)).count();
                count_callee_reads(&closure.function.0.lock().body.0, local, calls, captures);
            }
            _ => {}
        }
        value_children(value, local, calls, captures);
    }
    fn value_children(parent: &RValue, local: &RcLocal, calls: &mut usize, captures: &mut usize) {
        if matches!(parent, RValue::Closure(_)) {
            return;
        }
        parent.visit_rvalues(&mut |child| {
            value(child, local, calls, captures);
            true
        });
    }
    for statement in stmts {
        if let Statement::Call(call) = statement
            && matches!(call.value.as_ref(), RValue::Local(callee) if callee == local)
        {
            *calls += 1;
        }
        visit_stmt_rvalues(statement, &mut |v| {
            value(v, local, calls, captures);
            true
        });
        match statement {
            Statement::If(branch) => {
                count_callee_reads(&branch.then_block.lock().0, local, calls, captures);
                count_callee_reads(&branch.else_block.lock().0, local, calls, captures);
            }
            Statement::While(node) => count_callee_reads(&node.block.lock().0, local, calls, captures),
            Statement::Repeat(node) => count_callee_reads(&node.block.lock().0, local, calls, captures),
            Statement::NumericFor(node) => count_callee_reads(&node.block.lock().0, local, calls, captures),
            Statement::GenericFor(node) => count_callee_reads(&node.block.lock().0, local, calls, captures),
            _ => {}
        }
    }
}

fn value_leaves(stmts: &[Statement], out: &mut Vec<RValue>) {
    match stmts.iter().rev().find(|statement| !is_match_trivia(statement)) {
        Some(Statement::Return(ret)) => out.extend(ret.values.first().cloned()),
        Some(Statement::If(branch)) => {
            value_leaves(&branch.then_block.lock().0, out);
            value_leaves(&branch.else_block.lock().0, out);
        }
        _ => {}
    }
}

fn discard_body(stmts: &[Statement]) -> Option<Vec<Statement>> {
    let mut out = Vec::with_capacity(stmts.len() + 1);
    for statement in stmts {
        match statement {
            Statement::Return(ret) => {
                match ret.values.as_slice() {
                    [] | [RValue::Local(_) | RValue::Global(_) | RValue::Literal(_) | RValue::Closure(_)] => {}
                    [RValue::Call(call) | RValue::Select(Select::Call(call))] => out.push(Statement::Call(call.clone())),
                    [RValue::MethodCall(call) | RValue::Select(Select::MethodCall(call))] => {
                        out.push(Statement::MethodCall(call.clone()))
                    }
                    _ => return None,
                }
                out.push(Statement::Return(Return::default()));
            }
            Statement::If(branch) => {
                let then_block = discard_body(&branch.then_block.lock().0)?;
                let else_block = discard_body(&branch.else_block.lock().0)?;
                out.push(If::new(branch.condition.clone(), Block(then_block), Block(else_block)).into());
            }
            other if statement_has_return(other) => return None,
            other => out.push(other.clone()),
        }
    }
    Some(out)
}

fn first_values_returned(body: &[Statement]) -> Option<Vec<Statement>> {
    fn truncate(block: &mut [Statement], changed: &mut bool) -> bool {
        block.iter_mut().all(|statement| {
            if let Statement::Return(ret) = statement && ret.values.len() > 1 {
                if !ret.values[1..].iter().all(|value| matches!(value, RValue::Local(_) | RValue::Literal(_))) { return false; }
                ret.values.truncate(1);
                *changed = true;
                return true;
            }
            let mut fine = true;
            crate::functions::child_blocks(statement, &mut |child| fine = fine && truncate(&mut child.0, changed));
            fine
        })
    }
    let mut copy = crate::simplify_gotos::deep_clone_block(&Block(body.to_vec())).0;
    let mut changed = false;
    (truncate(&mut copy, &mut changed) && changed).then_some(copy)
}

fn classify_returns(body: &[Statement]) -> Option<(TKind, bool, Vec<Statement>)> {
    let mut has_void = false;
    let mut has_value = false;
    if returns_bad(body, &mut has_void, &mut has_value) {
        return None;
    }
    if !has_value {
        return Some((TKind::Void, false, canon(body)));
    }
    if !has_void {
        let pattern = canon(body);
        if value_leaf_shape(&pattern) || loop_return_split(&pattern).is_some() || loop_exit_shape(&pattern) {
            return Some((TKind::Value, false, pattern));
        }
    }
    let filled = canon(&returning_nil(body));
    (value_leaf_shape(&filled) || loop_return_split(&filled).is_some()).then_some((TKind::Value, true, filled))
}

const LOOP_EXIT_ANCHORS: usize = 2;

fn loop_return_split(pattern: &[Statement]) -> Option<usize> {
    let at = pattern.iter().position(|statement| {
        matches!(statement, Statement::GenericFor(_) | Statement::NumericFor(_) | Statement::While(_))
            && statement_has_return(statement)
    })?;
    let mut found = false;
    let exits = match &pattern[at] {
        Statement::GenericFor(node) => exits_once(&node.block.lock().0, &mut found),
        Statement::NumericFor(node) => exits_once(&node.block.lock().0, &mut found),
        Statement::While(node) => exits_once(&node.block.lock().0, &mut found),
        _ => false,
    };
    (exits && found && !block_has_return(&pattern[..at]) && value_leaf_shape(&pattern[at + 1..])).then_some(at)
}

fn local_tuple_return<'a>(body: &'a [Statement], parameters: &[RcLocal]) -> Option<(&'a [Statement], Vec<RcLocal>)> {
    let (Statement::Return(ret), rest) = body.split_last()? else {
        return None;
    };
    if ret.values.len() < 2 || block_has_return(rest) {
        return None;
    }
    let mut returned: Vec<RcLocal> = Vec::with_capacity(ret.values.len());
    let mut written: Option<FxHashSet<RcLocal>> = None;
    for value in &ret.values {
        let RValue::Local(local) = value else { return None };
        if parameters.contains(local) {
            let written = written.get_or_insert_with(|| {
                let mut written = FxHashSet::default();
                collect_written(rest, &mut written);
                written
            });
            if written.contains(local) {
                return None;
            }
            continue;
        }
        if written.is_some() || returned.contains(local) {
            return None;
        }
        returned.push(local.clone());
    }
    if returned.is_empty() {
        return None;
    }
    let declared = |local: &RcLocal| {
        rest.iter().any(|statement| {
            matches!(statement, Statement::Assign(a)
                if a.prefix && a.left.iter().any(|l| matches!(l, LValue::Local(x) if x == local)))
        })
    };
    if !returned.iter().all(declared) || returned.iter().any(|local| shares_cell(rest, local)) {
        return None;
    }
    Some((rest, returned))
}

fn shares_cell(body: &[Statement], local: &RcLocal) -> bool {
    let declares = |statement: &Statement| matches!(statement, Statement::Assign(assign)
        if assign.prefix && assign.left.iter().any(|left| left.as_local() == Some(local)));
    closures_capture_any(body, std::slice::from_ref(local))
        && body.iter().any(|statement| {
            let mut written = FxHashSet::default();
            if declares(statement) {
                let Statement::Assign(assign) = statement else { unreachable!() };
                assign.right.iter().for_each(|value| collect_written_in_closures(value, &mut written));
                return written.contains(local) || assign.right.is_empty();
            }
            collect_written(std::slice::from_ref(statement), &mut written);
            written.contains(local)
        })
}

fn closures_capture_any(stmts: &[Statement], locals: &[RcLocal]) -> bool {
    fn in_value(value: &RValue, locals: &[RcLocal]) -> bool {
        if let RValue::Closure(closure) = value {
            return closure.upvalues.iter().any(|upvalue| {
                let (Upvalue::Copy(captured) | Upvalue::Ref(captured)) = upvalue;
                locals.contains(captured)
            });
        }
        let mut found = false;
        value.visit_rvalues(&mut |child| {
            found = in_value(child, locals);
            !found
        });
        found
    }
    stmts.iter().any(|statement| {
        let mut found = false;
        visit_stmt_rvalues(statement, &mut |value| {
            found = in_value(value, locals);
            !found
        });
        found
            || match statement {
                Statement::If(f) => {
                    closures_capture_any(&f.then_block.lock().0, locals)
                        || closures_capture_any(&f.else_block.lock().0, locals)
                }
                Statement::While(w) => closures_capture_any(&w.block.lock().0, locals),
                Statement::Repeat(r) => closures_capture_any(&r.block.lock().0, locals),
                Statement::NumericFor(nf) => closures_capture_any(&nf.block.lock().0, locals),
                Statement::GenericFor(gf) => closures_capture_any(&gf.block.lock().0, locals),
                _ => false,
            }
    })
}

fn returning_nil(body: &[Statement]) -> Vec<Statement> {
    fn fill(stmts: &[Statement]) -> Vec<Statement> {
        let mut out: Vec<Statement> = stmts.iter().map(fill_statement).collect();
        if !matches!(out.last(), Some(Statement::Return(_))) && !ends_in_if_returning(&out) {
            out.push(Return::new(vec![RValue::Literal(Literal::Nil)]).into());
        }
        out
    }
    fn ends_in_if_returning(stmts: &[Statement]) -> bool {
        matches!(stmts.last(), Some(Statement::If(f))
            if matches!(f.then_block.lock().0.last(), Some(Statement::Return(_)))
                && matches!(f.else_block.lock().0.last(), Some(Statement::Return(_))))
    }
    fn fill_statement(statement: &Statement) -> Statement {
        match statement {
            Statement::Return(r) if r.values.is_empty() => Return::new(vec![RValue::Literal(Literal::Nil)]).into(),
            Statement::If(f) => If::new(
                f.condition.clone(),
                Block(fill_nested(&f.then_block.lock().0)),
                Block(fill_nested(&f.else_block.lock().0)),
            )
            .into(),
            other => other.clone(),
        }
    }
    fn fill_nested(stmts: &[Statement]) -> Vec<Statement> {
        stmts.iter().map(fill_statement).collect()
    }
    let mut out = fill_nested(body);
    match out.last_mut() {
        Some(Statement::If(f)) => {
            let filled = If::new(f.condition.clone(), Block(fill(&f.then_block.lock().0)), Block(fill(&f.else_block.lock().0)));
            *out.last_mut().unwrap() = filled.into();
        }
        Some(Statement::Return(_)) => {}
        _ => out.push(Return::new(vec![RValue::Literal(Literal::Nil)]).into()),
    }
    out
}

fn returns_bad(stmts: &[Statement], has_void: &mut bool, has_value: &mut bool) -> bool {
    for s in stmts {
        let bad = match s {
            Statement::Return(r) => {
                if r.values.is_empty() {
                    *has_void = true;
                    false
                } else if r.values.len() == 1 {
                    *has_value = true;
                    !is_truncatable_return_value(&r.values[0])
                } else {
                    true
                }
            }
            Statement::If(f) => {
                returns_bad(&f.then_block.lock().0, has_void, has_value)
                    || returns_bad(&f.else_block.lock().0, has_void, has_value)
            }
            Statement::While(w) => returns_bad(&w.block.lock().0, has_void, has_value),
            Statement::Repeat(r) => returns_bad(&r.block.lock().0, has_void, has_value),
            Statement::NumericFor(nf) => returns_bad(&nf.block.lock().0, has_void, has_value),
            Statement::GenericFor(gf) => returns_bad(&gf.block.lock().0, has_void, has_value),
            _ => false,
        };
        if bad {
            return true;
        }
    }
    false
}

pub(crate) fn is_scalar_return_value(rv: &RValue) -> bool {
    !matches!(
        rv,
        RValue::Call(_) | RValue::MethodCall(_) | RValue::VarArg(_) | RValue::Select(_)
    )
}

fn is_truncatable_return_value(rv: &RValue) -> bool {
    !matches!(rv, RValue::VarArg(_) | RValue::Select(Select::VarArg(_)))
}

fn value_leaf_shape(stmts: &[Statement]) -> bool {
    let Some((last, prefix)) = stmts.split_last() else {
        return false;
    };
    if block_has_return(prefix) {
        return false;
    }
    match last {
        Statement::Return(r) => r.values.len() == 1 && is_truncatable_return_value(&r.values[0]),
        Statement::If(f) => {
            let then_ok = value_leaf_shape(&f.then_block.lock().0);
            let else_ok = {
                let else_block = f.else_block.lock();
                !else_block.0.is_empty() && value_leaf_shape(&else_block.0)
            };
            then_ok && else_ok
        }
        _ => false,
    }
}

pub(crate) fn each_closure_decl(
    stmts: &[Statement],
    f: &mut impl FnMut(&RcLocal, &Arc<Mutex<Function>>),
) {
    for s in stmts {
        if let Statement::Assign(a) = s {
            if a.prefix
                && a.left.len() == 1
                && a.right.len() == 1
                && let LValue::Local(l) = &a.left[0]
                && let RValue::Closure(c) = &a.right[0]
            {
                f(l, &c.function.0);
            }
        }
        match s {
            Statement::If(fi) => {
                each_closure_decl(&fi.then_block.lock().0, f);
                each_closure_decl(&fi.else_block.lock().0, f);
            }
            Statement::While(w) => each_closure_decl(&w.block.lock().0, f),
            Statement::Repeat(r) => each_closure_decl(&r.block.lock().0, f),
            Statement::NumericFor(nf) => each_closure_decl(&nf.block.lock().0, f),
            Statement::GenericFor(gf) => each_closure_decl(&gf.block.lock().0, f),
            _ => {}
        }
        visit_stmt_rvalues(s, &mut |rv| {
            each_closure_in_rvalue(rv, f);
            true
        });
    }
}

fn each_closure_in_rvalue(rv: &RValue, f: &mut impl FnMut(&RcLocal, &Arc<Mutex<Function>>)) {
    match rv {
        RValue::Closure(c) => each_closure_decl(&c.function.0.lock().body.0, f),
        RValue::Call(c) => {
            each_closure_in_rvalue(&c.value, f);
            for a in &c.arguments {
                each_closure_in_rvalue(a, f);
            }
        }
        RValue::MethodCall(m) => {
            each_closure_in_rvalue(&m.value, f);
            for a in &m.arguments {
                each_closure_in_rvalue(a, f);
            }
        }
        RValue::Index(ix) => {
            each_closure_in_rvalue(&ix.left, f);
            each_closure_in_rvalue(&ix.right, f);
        }
        RValue::Unary(u) => each_closure_in_rvalue(&u.value, f),
        RValue::Binary(b) => {
            each_closure_in_rvalue(&b.left, f);
            each_closure_in_rvalue(&b.right, f);
        }
        RValue::Table(t) => {
            for (k, v) in &t.0 {
                if let Some(k) = k {
                    each_closure_in_rvalue(k, f);
                }
                each_closure_in_rvalue(v, f);
            }
        }
        RValue::Select(Select::Call(c)) => {
            each_closure_in_rvalue(&c.value, f);
            for a in &c.arguments {
                each_closure_in_rvalue(a, f);
            }
        }
        RValue::Select(Select::MethodCall(m)) => {
            each_closure_in_rvalue(&m.value, f);
            for a in &m.arguments {
                each_closure_in_rvalue(a, f);
            }
        }
        RValue::IfExpression(e) => {
            each_closure_in_rvalue(&e.condition, f);
            each_closure_in_rvalue(&e.then_value, f);
            each_closure_in_rvalue(&e.else_value, f);
        }
        _ => {}
    }
}

/// A body we refuse to treat as a de-inline pattern: contains gotos/labels,
/// comments, upvalue-close, lifter-internal for-nodes, or a nested closure whose
/// bytecode provenance is unavailable.
/// Return shape is handled separately by `classify_returns`.
pub(crate) fn body_unsafe(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| {
        if !visit_stmt_rvalues(s, &mut |rv| !rvalue_has_unproven_closure(rv)) {
            return true;
        }
        match s {
            Statement::Comment(_)
            | Statement::Goto(_)
            | Statement::Label(_)
            | Statement::Close(_)
            | Statement::NumForInit(_)
            | Statement::NumForNext(_)
            | Statement::GenericForInit(_)
            | Statement::GenericForNext(_) => true,
            Statement::If(f) => {
                body_unsafe(&f.then_block.lock().0) || body_unsafe(&f.else_block.lock().0)
            }
            Statement::While(w) => body_unsafe(&w.block.lock().0),
            Statement::Repeat(r) => body_unsafe(&r.block.lock().0),
            Statement::NumericFor(nf) => body_unsafe(&nf.block.lock().0),
            Statement::GenericFor(gf) => body_unsafe(&gf.block.lock().0),
            _ => false,
        }
    })
}

fn rvalue_has_unproven_closure(rv: &RValue) -> bool {
    match rv {
        RValue::Closure(closure) => closure.function.0.lock().bytecode_proto_id.is_none(),
        RValue::Index(i) => {
            rvalue_has_unproven_closure(&i.left) || rvalue_has_unproven_closure(&i.right)
        }
        RValue::Unary(u) => rvalue_has_unproven_closure(&u.value),
        RValue::Binary(b) => {
            rvalue_has_unproven_closure(&b.left) || rvalue_has_unproven_closure(&b.right)
        }
        RValue::Call(c) => {
            rvalue_has_unproven_closure(&c.value)
                || c.arguments.iter().any(rvalue_has_unproven_closure)
        }
        RValue::MethodCall(m) => {
            rvalue_has_unproven_closure(&m.value)
                || m.arguments.iter().any(rvalue_has_unproven_closure)
        }
        RValue::Table(t) => t.0.iter().any(|(k, v)| {
            k.as_ref().is_some_and(rvalue_has_unproven_closure) || rvalue_has_unproven_closure(v)
        }),
        RValue::Select(Select::Call(c)) => {
            rvalue_has_unproven_closure(&c.value)
                || c.arguments.iter().any(rvalue_has_unproven_closure)
        }
        RValue::Select(Select::MethodCall(m)) => {
            rvalue_has_unproven_closure(&m.value)
                || m.arguments.iter().any(rvalue_has_unproven_closure)
        }
        RValue::IfExpression(e) => {
            rvalue_has_unproven_closure(&e.condition)
                || rvalue_has_unproven_closure(&e.then_value)
                || rvalue_has_unproven_closure(&e.else_value)
        }
        _ => false,
    }
}

fn block_has_return(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::Return(_) => true,
        Statement::If(f) => {
            block_has_return(&f.then_block.lock().0) || block_has_return(&f.else_block.lock().0)
        }
        Statement::While(w) => block_has_return(&w.block.lock().0),
        Statement::Repeat(r) => block_has_return(&r.block.lock().0),
        Statement::NumericFor(nf) => block_has_return(&nf.block.lock().0),
        Statement::GenericFor(gf) => block_has_return(&gf.block.lock().0),
        _ => false,
    })
}

pub(crate) fn collect_declared_locals(stmts: &[Statement], out: &mut FxHashSet<RcLocal>) {
    for s in stmts {
        match s {
            Statement::Assign(a) if a.prefix => {
                for l in &a.left {
                    if let LValue::Local(x) = l {
                        out.insert(x.clone());
                    }
                }
            }
            Statement::If(f) => {
                collect_declared_locals(&f.then_block.lock().0, out);
                collect_declared_locals(&f.else_block.lock().0, out);
            }
            Statement::While(w) => collect_declared_locals(&w.block.lock().0, out),
            Statement::Repeat(r) => collect_declared_locals(&r.block.lock().0, out),
            Statement::NumericFor(nf) => {
                out.insert(nf.counter.clone());
                collect_declared_locals(&nf.block.lock().0, out);
            }
            Statement::GenericFor(gf) => {
                out.extend(gf.res_locals.iter().cloned());
                collect_declared_locals(&gf.block.lock().0, out);
            }
            _ => {}
        }
    }
}

pub(crate) fn collect_written(stmts: &[Statement], out: &mut FxHashSet<RcLocal>) {
    for s in stmts {
        match s {
            Statement::Assign(a) => {
                for l in &a.left {
                    if let LValue::Local(x) = l {
                        out.insert(x.clone());
                    }
                }
            }
            Statement::NumericFor(nf) => {
                out.insert(nf.counter.clone());
                collect_written(&nf.block.lock().0, out);
            }
            Statement::GenericFor(gf) => {
                for x in &gf.res_locals {
                    out.insert(x.clone());
                }
                collect_written(&gf.block.lock().0, out);
            }
            Statement::SetList(sl) => {
                out.insert(sl.object_local.clone());
            }
            Statement::If(f) => {
                collect_written(&f.then_block.lock().0, out);
                collect_written(&f.else_block.lock().0, out);
            }
            Statement::While(w) => collect_written(&w.block.lock().0, out),
            Statement::Repeat(r) => collect_written(&r.block.lock().0, out),
            _ => {}
        }
        visit_stmt_rvalues(s, &mut |rv| {
            collect_written_in_closures(rv, out);
            true
        });
    }
}

fn reads_on_evaluation(value: &RValue) -> Vec<&RcLocal> {
    let mut by_reference: FxHashMap<RcLocal, usize> = FxHashMap::default();
    let mut count = |value: &RValue| {
        if let RValue::Closure(closure) = value {
            for upvalue in &closure.upvalues {
                if let Upvalue::Ref(local) = upvalue {
                    *by_reference.entry(local.clone()).or_default() += 1;
                }
            }
        }
    };
    count(value);
    value.traverse_rvalues_ref(&mut count);
    value.values_read().into_iter().filter(|read| match by_reference.get_mut(*read) {
        Some(left) if *left > 0 => {
            *left -= 1;
            false
        }
        _ => true,
    }).collect()
}

fn collect_written_in_closures(rv: &RValue, out: &mut FxHashSet<RcLocal>) {
    match rv {
        RValue::Closure(c) => collect_written(&c.function.0.lock().body.0, out),
        RValue::Call(c) => {
            collect_written_in_closures(&c.value, out);
            for a in &c.arguments {
                collect_written_in_closures(a, out);
            }
        }
        RValue::MethodCall(m) => {
            collect_written_in_closures(&m.value, out);
            for a in &m.arguments {
                collect_written_in_closures(a, out);
            }
        }
        RValue::Index(i) => {
            collect_written_in_closures(&i.left, out);
            collect_written_in_closures(&i.right, out);
        }
        RValue::Unary(u) => collect_written_in_closures(&u.value, out),
        RValue::Binary(b) => {
            collect_written_in_closures(&b.left, out);
            collect_written_in_closures(&b.right, out);
        }
        RValue::Table(t) => {
            for (k, val) in &t.0 {
                if let Some(k) = k {
                    collect_written_in_closures(k, out);
                }
                collect_written_in_closures(val, out);
            }
        }
        RValue::Select(Select::Call(c)) => {
            collect_written_in_closures(&c.value, out);
            for a in &c.arguments {
                collect_written_in_closures(a, out);
            }
        }
        RValue::Select(Select::MethodCall(m)) => {
            collect_written_in_closures(&m.value, out);
            for a in &m.arguments {
                collect_written_in_closures(a, out);
            }
        }
        RValue::IfExpression(e) => {
            collect_written_in_closures(&e.condition, out);
            collect_written_in_closures(&e.then_value, out);
            collect_written_in_closures(&e.else_value, out);
        }
        _ => {}
    }
}

fn anchor_score(pattern: &[Statement], parameters: &[RcLocal]) -> usize {
    let mut used = FxHashSet::default();
    collect_reads(pattern, &mut used);
    collect_written(pattern, &mut used);
    let mut own = FxHashSet::default();
    collect_declared_locals(pattern, &mut own);
    let outer = used.iter().filter(|l| !own.contains(*l) && !parameters.contains(l)).count();
    anchors_in_block(pattern) + outer
}

fn anchors_in_block(stmts: &[Statement]) -> usize {
    let mut n = 0;
    for s in stmts {
        anchors_in_stmt(s, &mut n);
    }
    n
}

pub(crate) fn dbg_stmt_node_count(s: &Statement) -> usize {
    let mut n = 1usize;
    crate::deinline::visit_stmt_rvalues(s, &mut |rv| {
        n += dbg_rvalue_node_count(rv);
        true
    });
    match s {
        Statement::If(f) => {
            n += f
                .then_block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>();
            n += f
                .else_block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>();
        }
        Statement::While(w) => {
            n += w
                .block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>()
        }
        Statement::Repeat(r) => {
            n += r
                .block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>()
        }
        Statement::NumericFor(nf) => {
            n += nf
                .block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>()
        }
        Statement::GenericFor(gf) => {
            n += gf
                .block
                .lock()
                .0
                .iter()
                .map(dbg_stmt_node_count)
                .sum::<usize>()
        }
        _ => {}
    }
    n
}

fn dbg_rvalue_node_count(rv: &RValue) -> usize {
    1 + rv
        .rvalues()
        .iter()
        .map(|c| dbg_rvalue_node_count(c))
        .sum::<usize>()
}

fn anchors_in_stmt(s: &Statement, n: &mut usize) {
    match s {
        Statement::Assign(a) => {
            for l in &a.left {
                anchors_in_lvalue(l, n);
            }
            for r in &a.right {
                anchors_in_rvalue(r, n);
            }
        }
        Statement::Call(c) => {
            anchors_in_rvalue(&c.value, n);
            for a in &c.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        Statement::MethodCall(m) => {
            *n += 1;
            anchors_in_rvalue(&m.value, n);
            for a in &m.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        Statement::If(f) => {
            anchors_in_rvalue(&f.condition, n);
            for s in &f.then_block.lock().0 {
                anchors_in_stmt(s, n);
            }
            for s in &f.else_block.lock().0 {
                anchors_in_stmt(s, n);
            }
        }
        Statement::While(w) => {
            anchors_in_rvalue(&w.condition, n);
            for s in &w.block.lock().0 {
                anchors_in_stmt(s, n);
            }
        }
        Statement::Repeat(r) => {
            anchors_in_rvalue(&r.condition, n);
            for s in &r.block.lock().0 {
                anchors_in_stmt(s, n);
            }
        }
        Statement::NumericFor(nf) => {
            anchors_in_rvalue(&nf.initial, n);
            anchors_in_rvalue(&nf.limit, n);
            anchors_in_rvalue(&nf.step, n);
            for s in &nf.block.lock().0 {
                anchors_in_stmt(s, n);
            }
        }
        Statement::GenericFor(gf) => {
            for r in &gf.right {
                anchors_in_rvalue(r, n);
            }
            for s in &gf.block.lock().0 {
                anchors_in_stmt(s, n);
            }
        }
        Statement::SetList(sl) => {
            for v in &sl.values {
                anchors_in_rvalue(v, n);
            }
            if let Some(tail) = &sl.tail {
                anchors_in_rvalue(tail, n);
            }
        }
        Statement::Return(r) => {
            for v in &r.values {
                anchors_in_rvalue(v, n);
            }
        }
        _ => {}
    }
}

fn anchors_in_lvalue(l: &LValue, n: &mut usize) {
    match l {
        LValue::Global(_) => *n += 1,
        LValue::Index(i) => {
            anchors_in_rvalue(&i.left, n);
            anchors_in_rvalue(&i.right, n);
        }
        LValue::Local(_) => {}
    }
}

pub(crate) fn anchors_in_rvalue(rv: &RValue, n: &mut usize) {
    match rv {
        RValue::Global(_) | RValue::Literal(Literal::String(_)) => *n += 1,
        RValue::Closure(c) if c.function.0.lock().bytecode_proto_id.is_some() => *n += 2,
        RValue::Index(i) => {
            anchors_in_rvalue(&i.left, n);
            anchors_in_rvalue(&i.right, n);
        }
        RValue::Unary(u) => anchors_in_rvalue(&u.value, n),
        RValue::Binary(b) => {
            anchors_in_rvalue(&b.left, n);
            anchors_in_rvalue(&b.right, n);
        }
        RValue::IfExpression(e) => {
            anchors_in_rvalue(&e.condition, n);
            anchors_in_rvalue(&e.then_value, n);
            anchors_in_rvalue(&e.else_value, n);
        }
        RValue::Call(c) => {
            anchors_in_rvalue(&c.value, n);
            for a in &c.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        RValue::MethodCall(m) => {
            *n += 1;
            anchors_in_rvalue(&m.value, n);
            for a in &m.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        RValue::Table(t) => {
            for (k, v) in &t.0 {
                if let Some(k) = k {
                    anchors_in_rvalue(k, n);
                }
                anchors_in_rvalue(v, n);
            }
        }
        RValue::Select(Select::Call(c)) => {
            anchors_in_rvalue(&c.value, n);
            for a in &c.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        RValue::Select(Select::MethodCall(m)) => {
            *n += 1;
            anchors_in_rvalue(&m.value, n);
            for a in &m.arguments {
                anchors_in_rvalue(a, n);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Break, Closure, Comment, Empty, ForOrigin, ForPrepKind, Function, Global, Index, Local,
        VmProfileId,
    };
    use by_address::ByAddress;
    use parking_lot::Mutex;
    use rustc_hash::FxHashSet;

    fn unguard_reference(mut stmts: Vec<Statement>) -> Vec<Statement> {
        let mut out: Vec<Statement> = Vec::new();
        let mut i = 0;
        while i < stmts.len() {
            if let Statement::If(f) = &stmts[i] {
                let guard: Option<(Vec<Statement>, Option<RValue>)> = {
                    let then = f.then_block.lock();
                    let els = f.else_block.lock();
                    if els.0.is_empty() {
                        match then.0.split_last() {
                            Some((Statement::Return(r), prefix)) if r.values.is_empty() => {
                                Some((prefix.to_vec(), None))
                            }
                            Some((Statement::Return(r), prefix)) if r.values.len() == 1 => {
                                Some((prefix.to_vec(), Some(r.values[0].clone())))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                };
                if let Some((mut early_prefix, ret_val)) = guard {
                    if i + 1 < stmts.len() {
                        let cond = f.condition.clone();
                        let suffix: Vec<Statement> = stmts.split_off(i + 1);
                        let folded = unguard_reference(suffix);
                        if let Some(x) = ret_val {
                            early_prefix.push(Statement::Return(Return::new(vec![x])));
                        }
                        out.push(Statement::If(If::new(
                            negate_canon(cond),
                            Block(folded),
                            Block(early_prefix),
                        )));
                        return out;
                    }
                } else if i + 1 < stmts.len() && is_open_guard(f) {
                    let suffix: Vec<Statement> = stmts.split_off(i + 1);
                    let folded = unguard_reference(suffix);
                    out.extend(graft(vec![stmts[i].clone()], folded));
                    return out;
                }
            }
            out.push(stmts[i].clone());
            i += 1;
        }
        out
    }

    fn local(name: &str) -> RcLocal {
        RcLocal::new(Local::new(Some(name.to_string())))
    }

    fn global(name: &str) -> RValue {
        RValue::Global(Global::from(name))
    }

    fn string(value: &str) -> RValue {
        RValue::Literal(Literal::String(value.as_bytes().to_vec()))
    }

    fn number(value: f64) -> RValue {
        RValue::Literal(Literal::Number(value))
    }

    fn local_value(local: &RcLocal) -> RValue {
        RValue::Local(local.clone())
    }

    fn add_one(local: &RcLocal) -> RValue {
        RValue::Binary(Binary::new(
            local_value(local),
            number(1.0),
            BinaryOperation::Add,
        ))
    }

    fn assign_local(local: &RcLocal, value: RValue, prefix: bool) -> Statement {
        Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(local.clone())],
            right: vec![value],
            prefix,
            parallel: false, compound: false,
        })
    }

    fn return_one(value: RValue) -> Statement {
        Statement::Return(Return::new(vec![value]))
    }

    fn print_x() -> Statement {
        Statement::Call(Call::new(global("print"), vec![string("x")]))
    }

    #[test]
    fn stable_capture_snapshot_normalization_recovers_helper_calls() {
        let (events, note, label) = (local("events"), local("note"), local("label"));
        let snapshot = RcLocal::default();
        let insert = |table: &RcLocal, value| Statement::Call(Call::new(
            Index::new(global("table"), string("insert")).into(), vec![table.clone().into(), value]));
        let mut declaration = helper_with(&note, std::slice::from_ref(&label), vec![
            assign_local(&snapshot, events.clone().into(), true),
            global_call("before", vec![]).into(),
            insert(&snapshot, label.clone().into()),
            global_call("after", vec![]).into(),
        ]);
        declaration.as_assign_mut().unwrap().right[0].as_closure_mut().unwrap()
            .upvalues.push(Upvalue::Ref(events.clone()));
        let mut body = Block(vec![
            assign_local(&events, Table::default().into(), true), declaration,
            global_call("before", vec![]).into(), insert(&events, string("entry")),
            global_call("after", vec![]).into(),
        ]);
        deinline(&mut body);
        let output = body.to_string();
        assert!(output.contains("note(\"entry\") -- inferred equivalent call"), "{output}");
        assert_eq!(count_local_reads(&body.0, &snapshot), 0);
    }

    #[test]
    fn stable_capture_snapshot_normalization_keeps_import_and_effect_order() {
        let (source, alias, callee, helper) = (local("source"), local("v"), local("callee"), local("helper"));
        let mut declaration = helper_decl(&helper, vec![
            assign_local(&alias, source.clone().into(), true),
            assign_local(&callee, Index::new(global("table"), string("insert")).into(), true),
            global_call("change", vec![]).into(),
            Call::new(callee.clone().into(), vec![alias.clone().into(), string("entry")]).into(),
        ]);
        declaration.as_assign_mut().unwrap().right[0].as_closure_mut().unwrap()
            .upvalues.push(Upvalue::Ref(source.clone()));
        let mut body = Block(vec![assign_local(&source, Table::default().into(), true), declaration]);
        let captures = crate::deinline_safety::CaptureSafety::new(&body);
        assert!(normalize_stable_capture_snapshots(&mut body, &captures));
        let output = body.to_string();
        assert!(!output.contains("local v ="), "{output}");
        assert!(output.find("local callee = table.insert").unwrap() < output.find("change()").unwrap(), "{output}");
        assert!(output.contains("callee(source, \"entry\")"), "{output}");
        let captures = crate::deinline_safety::CaptureSafety::new(&body);
        assert!(!normalize_stable_capture_snapshots(&mut body, &captures));
    }

    #[test]
    fn stable_closure_snapshot_normalization_recovers_helper_calls() {
        for (shared, orphan) in [(false, false), (true, false), (false, true)] {
            let (events, refresh, target, first, second) =
                (local("events"), local("refresh"), local("target"), local("first"), local("second"));
            let snapshot = RcLocal::default();
            let literal = |target: &RcLocal, event_capture| closure_of(73, shared,
                vec![Upvalue::Copy(target.clone()), event_capture], vec![return_one(bin(
                    target.clone().into(), BinaryOperation::Concat,
                    RValue::Unary(Unary { node_origin: Default::default(), value: Box::new(events.clone().into()),
                        operation: UnaryOperation::Length }),
                ))]);
            let insert = |value| Statement::Call(Call::new(
                Index::new(global("table"), string("insert")).into(), vec![events.clone().into(), value]));
            let mut closure = literal(&target, Upvalue::Ref(events.clone()));
            closure.as_closure_mut().unwrap().node_origin = crate::node_origins::Origin::synthesized("closure_snapshot_fixture");
            let child = closure.as_closure().unwrap().function.clone();
            let child_before = child.lock().body.to_string();
            let mut call = insert(snapshot.clone().into());
            call.as_call_mut().unwrap().reconstruction_event = 73;
            let mut declaration = helper_with(&refresh, std::slice::from_ref(&target), vec![
                assign_local(&snapshot, closure, true), call,
            ]);
            let helper = declaration.as_assign_mut().unwrap().right[0].as_closure_mut().unwrap();
            helper.upvalues.push(Upvalue::Ref(events.clone()));
            let function = helper.function.clone();
            let mut orphans = Vec::new();
            let mut body = Block(vec![assign_local(&events, Table::default().into(), true)]);
            if orphan { orphans.push((refresh.clone(), helper.clone())); }
            else { body.0.push(declaration); }
            for (target, value) in [(&first, "x"), (&second, "y")] {
                body.0.push(assign_local(target, string(value), true));
                body.0.push(insert(literal(target, Upvalue::Copy(events.clone()))));
            }
            deinline_with_orphans(&mut body, &mut orphans);
            let rebuilt = body.0.iter().filter_map(Statement::as_call).filter(|call| {
                call.rebuilt.is_some() && matches!(&*call.value, RValue::Local(local) if local == &refresh)
            }).count();
            assert_eq!(rebuilt, if !shared && !orphan { 2 } else { 0 }, "{body}");
            assert_eq!(child.lock().body.to_string(), child_before);
            let helper = function.lock();
            if orphan {
                assert_eq!(helper.body.len(), 2);
            } else {
                let [Statement::Call(call)] = helper.body.0.as_slice() else { panic!("{}", helper.body) };
                assert_eq!(call.reconstruction_event, 73);
                let closure = call.arguments[1].as_closure().unwrap();
                assert!(Arc::ptr_eq(&closure.function.0, &child.0));
                assert_eq!(closure.upvalues, vec![Upvalue::Copy(target.clone()), Upvalue::Ref(events.clone())]);
                assert!(closure.node_origin.0.as_ref().unwrap().inlined);
                assert_eq!(closure.function.lock().closure_constant.is_some(), shared);
            }
        }
    }

    #[test]
    fn stable_closure_snapshot_normalization_preserves_unproved_snapshots() {
        for mode in ["source_write", "closure_write", "named", "protected", "multiple_reads",
            "multiple_writes", "captured", "intervening", "retained_helper", "incomplete"] {
            let source = local("source");
            let snapshot = if mode == "named" { local("callback") } else { RcLocal::default() };
            if mode == "protected" { snapshot.0.0.lock().4.conditional_result = true; }
            let closure = closure_of(73, false, vec![Upvalue::Copy(source.clone())],
                vec![return_one(source.clone().into())]);
            if mode == "retained_helper" {
                closure.as_closure().unwrap().function.lock().retain_for_reconstruction = true;
            }
            let mut arguments = vec![snapshot.clone().into()];
            if mode == "multiple_reads" { arguments.push(snapshot.clone().into()); }
            let mut body = Block(vec![assign_local(&source, string("before"), true),
                assign_local(&snapshot, closure, true), global_call("store", arguments).into()]);
            match mode {
                "source_write" => body.0.push(assign_local(&source, string("after"), false)),
                "closure_write" => body.0.push(return_one(closure_of(74, false, vec![Upvalue::Ref(source.clone())],
                    vec![assign_local(&source, string("after"), false)]))),
                "multiple_writes" => body.0.push(assign_local(&snapshot, global("other"), false)),
                "captured" => body.0.push(return_one(closure_of(74, false, vec![Upvalue::Copy(snapshot.clone())],
                    vec![return_one(snapshot.clone().into())]))),
                "intervening" => body.0.insert(2, global_call("change", vec![]).into()),
                _ => {}
            }
            let captures = if mode == "incomplete" { crate::deinline_safety::CaptureSafety::exhausted_for_tests() }
                else { crate::deinline_safety::CaptureSafety::new(&body) };
            let before = body.to_string();
            assert!(!normalize_stable_capture_snapshots(&mut body, &captures), "{mode}");
            assert_eq!(body.to_string(), before, "{mode}");
        }
    }

    #[test]
    fn stable_capture_snapshot_normalization_preserves_unproved_snapshots() {
        for mode in ["source_write", "closure_write", "copy_destination", "ref_destination",
            "named", "protected", "multiple_reads", "multiple_writes", "import", "incomplete"] {
            let (source, helper) = (local("source"), local("helper"));
            let alias = if mode == "named" { local("saved") } else { RcLocal::default() };
            if mode == "protected" { alias.0.0.lock().4.conditional_result = true; }
            let initializer = if mode == "import" { global("external") } else { source.clone().into() };
            let mut statements = vec![assign_local(&alias, initializer, true),
                global_call("change", vec![]).into(), return_one(alias.clone().into())];
            if mode == "multiple_reads" {
                statements[2] = Return::new(vec![alias.clone().into(), alias.clone().into()]).into();
            }
            if mode == "multiple_writes" {
                statements.insert(2, assign_local(&alias, string("changed"), false));
            }
            if mode == "closure_write" {
                statements.insert(1, assign_local(&source, string("changed"), false));
            }
            if mode.ends_with("_destination") {
                let capture = if mode == "copy_destination" { Upvalue::Copy(alias.clone()) } else { Upvalue::Ref(alias.clone()) };
                statements[2] = return_one(Closure { node_origin: Default::default(),
                    function: ByAddress(Arc::new(Mutex::new(Function {
                        body: Block(vec![return_one(alias.clone().into())]), ..Function::default()
                    }))), upvalues: vec![capture],
                }.into());
            }
            let mut declaration = helper_decl(&helper, statements);
            declaration.as_assign_mut().unwrap().right[0].as_closure_mut().unwrap()
                .upvalues.push(Upvalue::Ref(source.clone()));
            let mut body = Block(vec![assign_local(&source, Table::default().into(), true), declaration]);
            if mode == "source_write" { body.0.push(assign_local(&source, Table::default().into(), false)); }
            let captures = if mode == "incomplete" { crate::deinline_safety::CaptureSafety::exhausted_for_tests() }
                else { crate::deinline_safety::CaptureSafety::new(&body) };
            let before = body.to_string();
            assert!(!normalize_stable_capture_snapshots(&mut body, &captures), "mode {mode}");
            assert_eq!(body.to_string(), before, "mode {mode}");
        }
    }

    #[test]
    fn stable_capture_snapshot_normalization_skips_shared_and_cyclic_bodies() {
        for cyclic in [false, true] {
            let source = local("source");
            let snapshot = RcLocal::default();
            let function = ByAddress(Arc::new(Mutex::new(Function {
                body: Block(vec![assign_local(&snapshot, source.clone().into(), true),
                    return_one(snapshot.clone().into())]), ..Function::default()
            })));
            let closure = Closure { node_origin: Default::default(), function: function.clone(),
                upvalues: vec![Upvalue::Ref(source.clone())] };
            let mut body = Block(vec![assign_local(&source, Table::default().into(), true),
                assign_local(&local("first"), closure.clone().into(), true)]);
            if cyclic {
                function.lock().body.0.push(return_one(closure.clone().into()));
            } else {
                body.0.push(assign_local(&local("second"), closure.clone().into(), true));
            }
            let captures = crate::deinline_safety::CaptureSafety::new(&body);
            assert!(captures.complete());
            assert!(!captures.unique_function_bodies());
            let changed = normalize_stable_capture_snapshots(&mut body, &captures);
            let retained = matches!(&function.lock().body[0], Statement::Assign(assign)
                if assign.left[0].as_local() == Some(&snapshot));
            if cyclic { function.lock().body.0.pop(); }
            assert!(!changed && retained, "cyclic={cyclic}");
        }
    }

    #[test]
    fn seeded_specialization_folds_proved_imports_without_mutating_the_helper() {
        for (same_callee, orphan) in [(false, false), (true, false), (true, true)] {
            let (note, label, error) = (local("note"), local("label"), local("raise"));
            let helper = helper_with(&note, std::slice::from_ref(&label), vec![
                global_call("record", vec![label.clone().into()]).into(),
                if_stmt(bin(global("failure"), BinaryOperation::Equal, label.clone().into()), vec![
                    assign_local(&error, global("error"), true),
                    Call::new(error.into(), vec![bin(string("fault:"), BinaryOperation::Concat,
                        label.clone().into()), number(0.0)]).into(),
                ], vec![]),
            ]);
            let function = helper.as_assign().unwrap().right[0].as_closure().unwrap().function.clone();
            {
                let mut body = function.lock();
                let record = body.body[0].as_call_mut().unwrap();
                record.node_origin = crate::node_origins::Origin::synthesized("specialization_fixture");
                record.reconstruction_event = 73;
            }
            let before = function.lock().body.to_string();
            let mut orphans = Vec::new();
            let mut body = Block::default();
            if orphan {
                orphans.push((note.clone(), helper.as_assign().unwrap().right[0].as_closure().unwrap().clone()));
            } else {
                body.0.push(helper);
            }
            body.0.extend([
                global_call("record", vec![string("entry")]).into(),
                if_stmt(bin(global("failure"), BinaryOperation::Equal, string("entry")), vec![
                    global_call(if same_callee { "error" } else { "anotherError" }, vec![string("fault:entry"), number(0.0)]).into(),
                ], vec![]),
            ]);
            if orphan { deinline_with_orphans(&mut body, &mut orphans); } else { deinline(&mut body); }
            let output = body.to_string();
            assert_eq!(output.contains("note(\"entry\") -- inferred equivalent call"), same_callee && !orphan, "{output}");
            let function = function.lock();
            assert_eq!(function.body.to_string(), before, "same_callee={same_callee}, orphan={orphan}");
            let record = function.body[0].as_call().unwrap();
            let origin = record.node_origin.0.as_ref().unwrap();
            assert_eq!(record.reconstruction_event, 73);
            assert_eq!(origin.synthesized, Some("specialization_fixture"));
            assert!(!origin.cloned && !origin.inlined);
        }
    }

    #[test]
    fn specialized_concat_snapshot_recovers_discarded_calls_without_mutating_the_helper() {
        let (events, f, parameter, snapshot) = (local("events"), local("f"), local("p"), RcLocal::default());
        let concat = |value| bin(string("f"), BinaryOperation::Concat, value);
        let insert = |value| Call::new(Index::new(global("table"), string("insert")).into(),
            vec![events.clone().into(), value]);
        let mut declaration = helper_with(&f, std::slice::from_ref(&parameter), vec![
            assign_local(&snapshot, concat(parameter.clone().into()), true),
            insert(snapshot.clone().into()).into(), return_one(parameter.clone().into()),
        ]);
        let closure = declaration.as_assign_mut().unwrap().right[0].as_closure_mut().unwrap();
        closure.upvalues.push(Upvalue::Ref(events.clone()));
        let function = closure.function.clone();
        function.lock().body[1].as_call_mut().unwrap().reconstruction_event = 73;
        let original = function.lock().body.to_string();
        let mut body = Block(vec![assign_local(&events, Table::default().into(), true), declaration,
            insert(concat(number(0.0))).into(), insert(concat(number(1.0))).into(),
            return_one(events.clone().into())]);
        deinline(&mut body);
        let output = body.to_string();
        for value in [0, 1] {
            assert!(output.contains(&format!("f({value}) -- inferred equivalent call")), "{output}");
        }
        let function = function.lock();
        assert_eq!(function.body.to_string(), original);
        assert_eq!(function.body[1].as_call().unwrap().reconstruction_event, 73);
    }

    #[test]
    fn specialized_concat_snapshot_refuses_unknown_and_observable_operands() {
        let (parameter, snapshot, events) = (local("p"), RcLocal::default(), local("events"));
        let concat = |value| bin(string("f"), BinaryOperation::Concat, value);
        let insert = |value| Statement::Call(Call::new(Index::new(global("table"), string("insert")).into(),
            vec![events.clone().into(), value]));
        let pattern = vec![assign_local(&snapshot, concat(parameter.clone().into()), true), insert(snapshot.clone().into())];
        let mut target = void_target(canon(&pattern), [snapshot].into_iter().collect());
        target.params.insert(parameter.clone());
        target.param_order = vec![parameter];
        target.specializable = true;
        target.specialized_floor = 0;
        target.captures = std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(&Block(pattern)));
        assert!(try_unify_specialized_site(&target, &[insert(concat(number(7.0)))], None).is_some());
        for value in [local("unknown").into(), Table::default().into(), Literal::Nil.into(), Literal::Boolean(true).into(),
            global("external"), global_call("effect", vec![]).into(), number(std::f64::consts::PI),
            number(f64::INFINITY), number(f64::NAN), Literal::Vector(1.0, 2.0, 3.0).into()]
        {
            assert!(try_unify_specialized_site(&target, &[insert(concat(value.clone()))], None).is_none(), "{value}");
        }
        assert!(try_unify_specialized_site(&target,
            &[global_call("anotherInsert", vec![events.into(), concat(number(7.0))]).into()], None).is_none());
    }

    #[test]
    fn specialized_concat_snapshot_preserves_unproved_bindings_and_orphans() {
        for mode in ["named", "protected", "copy", "ref", "reassigned", "multiple_reads", "orphan", "incomplete"] {
            let parameter = local("p");
            let snapshot = if mode == "named" { local("saved") } else { RcLocal::default() };
            if mode == "protected" { snapshot.0.0.lock().4.conditional_result = true; }
            let concat = |value| bin(string("f"), BinaryOperation::Concat, value);
            let mut arguments = vec![snapshot.clone().into()];
            if mode == "multiple_reads" { arguments.push(snapshot.clone().into()); }
            let pattern = vec![assign_local(&snapshot, concat(parameter.clone().into()), true),
                global_call("consume", arguments).into()];
            let mut full = Block(pattern.clone());
            if mode == "reassigned" { full.0.push(assign_local(&snapshot, string("later"), false)); }
            if mode == "copy" || mode == "ref" {
                full.0.push(return_one(Closure { node_origin: Default::default(),
                    function: ByAddress(Arc::new(Mutex::new(Function {
                        body: Block(vec![return_one(snapshot.clone().into())]), ..Function::default()
                    }))), upvalues: vec![if mode == "copy" { Upvalue::Copy(snapshot.clone()) } else { Upvalue::Ref(snapshot.clone()) }],
                }.into()));
            }
            let mut target = void_target(canon(&pattern), [snapshot].into_iter().collect());
            target.params.insert(parameter.clone());
            target.param_order = vec![parameter.clone()];
            target.specializable = true;
            target.specialized_floor = 0;
            target.captures = std::rc::Rc::new(if mode == "incomplete" {
                crate::deinline_safety::CaptureSafety::exhausted_for_tests()
            } else { crate::deinline_safety::CaptureSafety::new(&full) });
            if mode == "orphan" { target.orphan = Some(None); }
            let before = Block(target.pat.clone()).to_string();
            let candidate = [global_call("consume", vec![concat(number(7.0))]).into()];
            assert!(try_unify_specialized_site(&target, &candidate, None).is_none(), "{mode}");
            assert_eq!(Block(target.pat.clone()).to_string(), before, "{mode}");
            let mut specialized = canon(&target.pat);
            specialize_block(&mut specialized, &[(parameter, number(7.0))].into_iter().collect());
            assert!(!fold_specialized_leading_concat(&target, &mut specialized), "{mode}");
        }
    }

    #[test]
    fn fold_context_records_equations_only_for_foldable_values() {
        let k = local("k");
        let n = local("n");
        let frames = local("frames");
        let params: FxHashSet<RcLocal> = [k.clone()].into_iter().collect();
        let locals = FxHashSet::default();
        let helpers = {
            let function = Arc::new(Mutex::new(Function {
                parameters: vec![n.clone()],
                body: Block(vec![return_one(RValue::Binary(Binary::new(local_value(&n), number(60.0), BinaryOperation::Div)))]),
                bytecode_proto_id: Some(1),
                ..Function::default()
            }));
            let counts: FxHashMap<RcLocal, usize> = [(frames.clone(), 1)].into_iter().collect();
            fold::PureHelpers::of(&[(frames.clone(), function)], &counts)
        };
        assert!(helpers.get(&frames).is_some());
        let with = MatchCtx { params: &params, locals: &locals, captures: None, fold: Some(&helpers), statement: false };
        let without = MatchCtx { params: &params, locals: &locals, captures: None, fold: None, statement: true };
        let one_minus_k = RValue::Binary(Binary::new(number(1.0), local_value(&k), BinaryOperation::Sub));
        let mut b = Bindings::default();
        assert!(unify_rvalue(&with, &one_minus_k, &number(0.5), &mut b).is_ok());
        assert_eq!(b.equations.len(), 1);
        assert!(unify_rvalue(&without, &one_minus_k, &number(0.5), &mut Bindings::default()).is_err());
        let site_call = RValue::Call(Call::new(local_value(&frames), vec![number(6.0)]));
        let mut b = Bindings::default();
        assert!(unify_rvalue(&with, &one_minus_k, &site_call, &mut b).is_ok());
        assert!(matches!(b.equations.as_slice(), [(_, Literal::Number(value))] if value.to_bits() == (6.0f64 / 60.0).to_bits()));
        let pow = RValue::Binary(Binary::new(local_value(&k), number(2.0), BinaryOperation::Pow));
        let mut b = Bindings::default();
        assert!(unify_rvalue(&with, &pow, &number(9.0), &mut b).is_ok());
        assert_eq!(b.equations.len(), 1);
        let math_pow = |exponent: RValue| RValue::Call(Call::new(RValue::Index(Index::new(global("math"), string("pow"))), vec![number(10.0), exponent]));
        let mut b = Bindings::default();
        assert!(unify_rvalue(&with, &math_pow(local_value(&k)), &number(100.0), &mut b).is_ok());
        assert_eq!(b.equations.len(), 1);
        for ctx in [&with, &without] {
            assert!(unify_rvalue(ctx, &math_pow(local_value(&k)), &math_pow(number(2.0)), &mut Bindings::default()).is_err());
            assert!(unify_rvalue(ctx, &math_pow(number(2.0)), &math_pow(number(2.0)), &mut Bindings::default()).is_ok());
        }
        let floor = RValue::Call(Call::new(RValue::Index(Index::new(global("math"), string("floor"))), vec![local_value(&k)]));
        let constant = RValue::Binary(Binary::new(number(1.0), number(2.0), BinaryOperation::Sub));
        for pattern in [&floor, &constant] {
            assert!(unify_rvalue(&with, pattern, &number(9.0), &mut Bindings::default()).is_err());
        }
        let bare = RValue::Binary(Binary::new(local_value(&k), local_value(&k), BinaryOperation::Concat));
        assert!(unify_rvalue(&with, &bare, &string("ab"), &mut Bindings::default()).is_err());
        let concat = RValue::Binary(Binary::new(string("a"), local_value(&k), BinaryOperation::Concat));
        let mut b = Bindings::default();
        assert!(unify_rvalue(&with, &concat, &string("ab"), &mut b).is_ok());
        assert!(matches!(b.equations.as_slice(), [(_, Literal::String(text))] if text == b"ab"));
    }

    #[test]
    fn left_out_read_parameters_get_nil_after_a_spreading_argument() {
        let spreading = RValue::Call(Call::new(global("g"), vec![]));
        let mut args = vec![spreading.clone()];
        fill_left_out(&mut args, 2);
        assert_eq!(args, vec![spreading.clone(), RValue::Literal(Literal::Nil)]);
        let mut args = vec![number(1.0)];
        fill_left_out(&mut args, 2);
        assert_eq!(args.len(), 1);
        let mut args = vec![spreading];
        fill_left_out(&mut args, 1);
        assert_eq!(args.len(), 1);
    }

    #[test]
    fn a_flag_enables_only_through_ifs_without_else() {
        let flag = local("flag");
        let guard = |condition: RValue, otherwise: Vec<Statement>| {
            Statement::If(If::new(condition, Block(vec![print_x()]), Block(otherwise)))
        };
        assert!(enables_only(&[print_x(), guard(local_value(&flag), vec![])], &flag));
        assert!(!enables_only(&[guard(local_value(&flag), vec![print_x()])], &flag));
        let negated = RValue::Unary(Unary::new(local_value(&flag), UnaryOperation::Not));
        assert!(!enables_only(&[guard(negated, vec![])], &flag));
        let select = RValue::Binary(Binary::new(
            RValue::Binary(Binary::new(local_value(&flag), number(0.0), BinaryOperation::And)),
            number(1.0),
            BinaryOperation::Or,
        ));
        let other = local("other");
        assert!(!enables_only(&[guard(local_value(&flag), vec![]), assign_local(&other, select, true)], &flag));
        assert!(!enables_only(&[print_x()], &flag));
    }

    fn void_target(pat: Vec<Statement>, locals: FxHashSet<RcLocal>) -> Target {
        let pat0 = pat.first().expect("test pat must be non-empty");
        let pat0_kind = std::mem::discriminant(pat0);
        let pat0_anchor_key = stmt_anchor_key(pat0);
        Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: pat.len(),
            pat_spine_len: tail_spine_len(&pat),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params: FxHashSet::default(),
            locals,
            param_order: Vec::new(),
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        }
    }

    #[test]
    fn written_upvalues_are_not_local_binders() {
        let state = local("state");
        let other = local("other");
        let pat = canon(&[print_x(), assign_local(&state, add_one(&state), false)]);

        let mut declared = FxHashSet::default();
        collect_declared_locals(&pat, &mut declared);
        assert!(!declared.contains(&state));

        let target = void_target(pat, declared);
        let cand = canon(&[print_x(), assign_local(&other, add_one(&other), false)]);

        assert!(try_unify_site(&target, &cand, None).is_none());
    }

    #[test]
    fn written_argument_copies_keep_order_dependencies_without_truncation() {
        let p = local("p"); let q = local("q"); let a = local("a"); let b = local("b");
        let mut target = void_target(vec![print_x()], [p.clone(), q.clone()].into_iter().collect());
        target.param_order = vec![p.clone(), q.clone()];
        target.written_params = target.param_order.clone();
        let bindings = Bindings { locals: [(p, a.clone()), (q, b.clone())].into_iter().collect(), ..Default::default() };
        let unified = finish_unified(&target, &[], bindings, None).unwrap();
        let first: RValue = Call::new(global("first"), vec![]).into();
        let last: RValue = Call::new(global("last"), vec![]).into();
        let copy = |local: &RcLocal, init: RValue| assign_local(local, init, true);
        let absorbed = |stmts: Vec<Statement>| {
            let at = stmts.len() - 1;
            absorb_arguments(&stmts, at, &target, Hit::call(&target, 1, unified.clone(), Vec::new()), &mut Liveness::default(), false)
        };
        let hit = absorbed(vec![copy(&a, first.clone()), copy(&b, last.clone()), print_x()]).unwrap();
        assert_eq!(hit.absorbed, 2);
        assert!(hit.args.iter().all(|v| matches!(v, RValue::Call(_))));
        let hit = absorbed(vec![copy(&b, last.clone()), copy(&a, first.clone()), print_x()]).unwrap();
        assert_eq!(hit.absorbed, 1);
        assert!(matches!(&hit.args[1], RValue::Local(local) if *local == b));
        assert!(absorbed(vec![copy(&a, first), copy(&b, a.clone().into()), print_x()]).is_none());
    }

    fn helper_decl(name: &RcLocal, body: Vec<Statement>) -> Statement {
        let function = Function { body: Block(body), ..Function::default() };
        assign_local(
            name,
            RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(function))),
                upvalues: Vec::new(),
            }),
            true,
        )
    }

    fn global_call(name: &str, arguments: Vec<RValue>) -> Call {
        Call::new(global(name), arguments)
    }

    #[test]
    fn a_flagged_loop_exit_is_the_helpers_return_only_at_the_end() {
        let ok = local("ok");
        let exit = |flag: &RcLocal, tail: Vec<Statement>| {
            let mut body = vec![Statement::If(If::new(
                global("d"),
                Block(vec![
                    assign_local(flag, boolean(false), false),
                    Statement::Break(Break {}),
                ]),
                Block::default(),
            ))];
            body.extend(tail);
            vec![
                assign_local(flag, boolean(true), true),
                Statement::While(While::new(global("c"), Block(body))),
                Statement::If(If::new(local_value(flag), Block(vec![print_x()]), Block::default())),
            ]
        };
        let (unflagged, flags) = unflag_loop_exits(&exit(&ok, Vec::new())).expect("flag lowered");
        assert!(flags.contains(&ok));
        assert_eq!(
            Block(unflagged).to_string(),
            "while c do\n\tif d then\n\t\treturn\n\tend\nend\n\nprint(\"x\")"
        );

        let mut followed = exit(&ok, Vec::new());
        followed.push(print_x());
        assert!(unflag_loop_exits(&followed).is_none());
        let plain_break = exit(&ok, vec![Statement::Break(Break {})]);
        assert!(unflag_loop_exits(&plain_break).is_none());
        let reads = exit(&ok, Vec::new());
        if let Statement::If(guard) = &reads[2] {
            guard.then_block.lock().0.push(Statement::Call(Call::new(global("print"), vec![local_value(&ok)])));
        }
        assert!(unflag_loop_exits(&reads).is_none());
    }

    #[test]
    fn a_value_returned_from_inside_a_loop_rebuilds_from_its_flagged_exit() {
        let (helper, items, name, item) = (local("findItem"), local("items"), local("name"), local("item"));
        let named = |of: &RcLocal, name: RValue| {
            RValue::Binary(Binary::new(
                RValue::Index(crate::Index::new(local_value(of), string("Name"))),
                name,
                BinaryOperation::Equal,
            ))
        };
        let helper_body = |tail: RValue| {
            vec![
                Statement::GenericFor(GenericFor::new(
                    vec![local("_"), item.clone()],
                    vec![local_value(&items)],
                    Block(vec![Statement::If(If::new(
                        named(&item, local_value(&name)),
                        Block(vec![return_one(local_value(&item))]),
                        Block::default(),
                    ))]),
                )),
                return_one(tail),
            ]
        };
        let declare = |helper_body: Vec<Statement>| {
            let declaration = helper_decl(&helper, helper_body);
            if let Statement::Assign(assign) = &declaration
                && let RValue::Closure(closure) = &assign.right[0]
            {
                closure.function.lock().parameters = vec![items.clone(), name.clone()];
            }
            declaration
        };
        let (list, key, found, ok, x) = (local("list"), local("key"), local("found"), local("ok"), local("x"));
        let site = |exit: Vec<Statement>, after: Vec<Statement>| {
            let mut found_declaration = Assign::new(vec![LValue::Local(found.clone())], vec![RValue::Literal(Literal::Nil)]);
            found_declaration.prefix = true;
            let mut block = vec![
                found_declaration.into(),
                assign_local(&ok, boolean(true), true),
                Statement::GenericFor(GenericFor::new(
                    vec![local("_"), x.clone()],
                    vec![local_value(&list)],
                    Block(vec![Statement::If(If::new(named(&x, local_value(&key)), Block(exit), Block::default()))]),
                )),
            ];
            block.extend(after);
            block.push(Statement::Call(global_call("print", vec![local_value(&found)])));
            block
        };
        let leave = || {
            vec![
                assign_local(&found, local_value(&x), false),
                assign_local(&ok, boolean(false), false),
                Statement::Break(Break {}),
            ]
        };
        let rebuilt = |helper_body: Vec<Statement>, site: Vec<Statement>| {
            let mut block = Block(vec![declare(helper_body)]);
            block.0.extend(site);
            deinline(&mut block);
            block.to_string()
        };

        let output = rebuilt(helper_body(RValue::Literal(Literal::Nil)), site(leave(), Vec::new()));
        assert!(output.contains("print(findItem(list, key))"), "{output}");
        assert!(!output.contains("break"), "{output}");

        let fallback = |found: &RcLocal| {
            Statement::If(If::new(
                local_value(&ok),
                Block(vec![assign_local(found, string("none"), false)]),
                Block::default(),
            ))
        };
        let output = rebuilt(helper_body(string("none")), site(leave(), vec![fallback(&found)]));
        assert!(output.contains("print(findItem(list, key))"), "{output}");

        let keeps_looping = vec![assign_local(&found, local_value(&x), false)];
        let output = rebuilt(helper_body(RValue::Literal(Literal::Nil)), site(keeps_looping, Vec::new()));
        assert!(!output.contains("findItem(list"), "{output}");
        let mut plain_break = leave();
        plain_break.remove(1);
        let output = rebuilt(helper_body(RValue::Literal(Literal::Nil)), site(plain_break, Vec::new()));
        assert!(!output.contains("findItem(list"), "{output}");
        let read_flag = vec![Statement::Call(global_call("print", vec![local_value(&ok)]))];
        let output = rebuilt(helper_body(RValue::Literal(Literal::Nil)), site(leave(), read_flag));
        assert!(!output.contains("findItem(list"), "{output}");
        let output = rebuilt(helper_body(string("none")), site(leave(), Vec::new()));
        assert!(!output.contains("findItem(list"), "{output}");
    }

    #[test]
    fn a_numeric_loop_with_two_returns_or_none_after_it_rebuilds() {
        let (helper, list, i, n) = (local("classify"), local("list"), local("i"), local("n"));
        let numeric = |counter: &RcLocal, body: Vec<Statement>| {
            Statement::NumericFor(Box::new(NumericFor::new(
                number(1.0),
                RValue::Unary(Unary::new(local_value(&list), UnaryOperation::Length)),
                number(1.0),
                counter.clone(),
                Block(body),
            )))
        };
        let test = |name: &str, of: &RcLocal| RValue::Call(global_call(name, vec![local_value(of)]));
        let guard = |condition: RValue, then_block: Vec<Statement>, else_block: Vec<Statement>| {
            Statement::If(If::new(condition, Block(then_block), Block(else_block)))
        };
        let run = |helper_body: Vec<Statement>, site: Vec<Statement>| {
            let declaration = helper_decl(&helper, helper_body);
            if let Statement::Assign(assign) = &declaration
                && let RValue::Closure(closure) = &assign.right[0]
            {
                closure.function.lock().parameters = vec![list.clone()];
            }
            let mut block = Block(vec![declaration]);
            block.0.extend(site);
            deinline(&mut block);
            block.to_string()
        };
        let (r, ok) = (local("r"), local("ok"));
        let declare_r = || {
            let mut declaration = Assign::new(vec![LValue::Local(r.clone())], vec![RValue::Literal(Literal::Nil)]);
            declaration.prefix = true;
            Statement::from(declaration)
        };
        let leave = |value: RValue| vec![assign_local(&r, value, false), assign_local(&ok, boolean(false), false), Statement::Break(Break {})];
        let use_r = || Statement::Call(global_call("print", vec![local_value(&r)]));

        let helper_body = vec![
            numeric(&i, vec![
                guard(test("a", &i), vec![return_one(string("x"))], vec![]),
                guard(test("b", &i), vec![return_one(string("y"))], vec![]),
            ]),
            return_one(string("none")),
        ];
        let site = vec![
            declare_r(),
            assign_local(&ok, boolean(true), true),
            numeric(&n, vec![guard(test("a", &n), leave(string("x")), vec![guard(test("b", &n), leave(string("y")), vec![])])]),
            guard(local_value(&ok), vec![assign_local(&r, string("none"), false)], vec![]),
            use_r(),
        ];
        let output = run(helper_body, site);
        assert!(output.contains("print(classify(list))"), "{output}");

        let helper_body = vec![numeric(&i, vec![guard(test("a", &i), vec![return_one(local_value(&i))], vec![])])];
        let site = vec![
            declare_r(),
            assign_local(&ok, boolean(true), true),
            numeric(&n, vec![guard(test("a", &n), leave(local_value(&n)), vec![])]),
            use_r(),
        ];
        let output = run(helper_body, site);
        assert!(output.contains("local r = classify(list)"), "{output}");
    }

    #[test]
    fn a_constant_argument_folded_away_is_inferred_from_its_truth() {
        let declare = |helper: &RcLocal, parameters: Vec<RcLocal>, body: Vec<Statement>| {
            let declaration = helper_decl(helper, body);
            if let Statement::Assign(assign) = &declaration
                && let RValue::Closure(closure) = &assign.right[0]
            {
                closure.function.lock().parameters = parameters;
            }
            declaration
        };
        let store = |object: &RcLocal, field: &str, value: RValue| {
            Statement::Assign(Assign::new(
                vec![LValue::Index(crate::Index::new(local_value(object), string(field)))],
                vec![value],
            ))
        };
        let method = |object: &RcLocal, name: &str| {
            Statement::MethodCall(MethodCall::new(local_value(object), name.to_string(), Vec::new()))
        };
        let select = |condition: RValue, yes: RValue, no: RValue| {
            RValue::Binary(Binary::new(RValue::Binary(Binary::new(condition, yes, BinaryOperation::And)), no, BinaryOperation::Or))
        };
        let run = |block: Vec<Statement>| {
            let mut block = Block(block);
            deinline(&mut block);
            block.to_string()
        };

        let (fade, frame, visible, part) = (local("fade"), local("frame"), local("visible"), local("part"));
        let fade_body = vec![
            store(&frame, "Transparency", select(local_value(&visible), number(0.0), number(1.0))),
            method(&frame, "Play"),
        ];
        let output = run(vec![
            declare(&fade, vec![frame.clone(), visible.clone()], fade_body.clone()),
            store(&part, "Transparency", number(1.0)),
            method(&part, "Play"),
            store(&part, "Transparency", number(0.0)),
            method(&part, "Play"),
        ]);
        assert!(output.contains("fade(part, false)") && output.contains("fade(part, true)"), "{output}");
        let output = run(vec![
            declare(&fade, vec![frame.clone(), visible.clone()], fade_body),
            store(&part, "Transparency", number(0.5)),
            method(&part, "Play"),
        ]);
        assert!(!output.contains("fade(part"), "{output}");

        let (attach, item, parent, root) = (local("attach"), local("item"), local("parent"), local("root"));
        let output = run(vec![
            declare(&attach, vec![item.clone(), parent.clone()], vec![
                store(&item, "Parent", RValue::Binary(Binary::new(local_value(&parent), local_value(&root), BinaryOperation::Or))),
                method(&item, "Init"),
            ]),
            store(&part, "Parent", local_value(&root)),
            method(&part, "Init"),
        ]);
        assert!(output.contains("attach(part)"), "{output}");

        let (add, timeout) = (local("add"), local("timeout"));
        let output = run(vec![
            declare(&add, vec![item.clone(), timeout.clone()], vec![
                method(&item, "Init"),
                store(&item, "Ready", RValue::Literal(Literal::Boolean(true))),
                Statement::If(If::new(local_value(&timeout), Block(vec![store(&item, "Value", local_value(&timeout))]), Block::default())),
            ]),
            method(&part, "Init"),
            store(&part, "Ready", RValue::Literal(Literal::Boolean(true))),
        ]);
        assert!(output.contains("add(part)"), "{output}");

        let (emit, enabled) = (local("emit"), local("enabled"));
        let work_both = || Statement::Call(global_call("work", vec![string("a"), string("b")]));
        let work = |name: &str| Statement::Call(global_call("work", vec![string(name)]));
        let output = run(vec![
            declare(&emit, vec![enabled.clone()], vec![Statement::If(If::new(local_value(&enabled), Block(vec![work_both()]), Block::default()))]),
            print_x(),
            work_both(),
        ]);
        assert!(output.contains("emit(true)") && !output.contains("emit(false)"), "{output}");
        let output = run(vec![
            declare(&emit, vec![enabled.clone()], vec![Statement::If(If::new(local_value(&enabled), Block(vec![work("a")]), Block::default()))]),
            print_x(),
            work("a"),
        ]);
        assert!(!output.contains("emit(true)"), "{output}");

        let (start, time, t) = (local("start"), local("time"), local("t"));
        let cancel = || Statement::Call(global_call("cancel", vec![string("x")]));
        let work = |of: &RcLocal| Statement::Call(global_call("work", vec![local_value(of)]));
        let body = |time: &RcLocal| {
            vec![cancel(), Statement::If(If::new(local_value(time), Block(vec![work(time)]), Block::default()))]
        };
        let mut site = body(&t);
        site.insert(0, declare(&start, vec![time.clone()], body(&time)));
        let output = run(site);
        assert!(output.contains("start(t)") && output.matches("cancel(").count() == 1, "{output}");
        let now = local("now");
        let mut site = vec![
            cancel(),
            Statement::If(If::new(local_value(&now), Block(vec![Statement::Call(global_call("work", vec![local_value(&now), number(1.0)]))]), Block::default())),
        ];
        site.insert(0, declare(&start, vec![time.clone()], body(&time)));
        let output = run(site);
        assert!(output.matches("cancel(").count() == 2, "{output}");
    }

    #[test]
    fn a_local_the_until_condition_reads_is_not_the_helpers() {
        let body = |ready: &RcLocal| {
            vec![
                assign_local(ready, RValue::Call(global_call("make", vec![string("ready")])), true),
                Statement::Call(global_call("print", vec![local_value(ready)])),
            ]
        };
        let site = |condition: RValue, ready: &RcLocal| {
            Statement::Repeat(Repeat::new(condition, Block(body(ready))))
        };
        let helper = local("helper");
        let ready = local("ready");
        let mut block = Block(vec![
            helper_decl(&helper, body(&local("ready"))),
            site(local_value(&ready), &ready),
        ]);
        deinline(&mut block);
        assert_eq!(block.to_string().matches("helper()").count(), 1, "{block}");

        let other = local("ready");
        let mut block = Block(vec![
            helper_decl(&helper, body(&local("ready"))),
            site(global("done"), &other),
        ]);
        deinline(&mut block);
        assert_eq!(block.to_string().matches("helper()").count(), 2, "{block}");
    }

    #[test]
    fn a_rebuilt_value_keeps_the_locals_its_statement_still_uses() {
        let helper = local("helper");
        let pattern_temp = local("temp");
        let source = |temp: &RcLocal| {
            assign_local(temp, RValue::Call(global_call("source", vec![string("key")])), true)
        };
        let not_nil = |temp: &RcLocal| {
            RValue::Binary(Binary::new(local_value(temp), RValue::Literal(Literal::Nil), BinaryOperation::NotEqual))
        };
        let helper_body = vec![source(&pattern_temp), return_one(not_nil(&pattern_temp))];
        let temp = local("temp");
        let use_temp = |then_block: Vec<Statement>| {
            Statement::If(If::new(not_nil(&temp), Block(then_block), Block::default()))
        };
        let mut block = Block(vec![
            helper_decl(&helper, helper_body.clone()),
            source(&temp),
            use_temp(vec![Statement::Call(global_call("print", vec![local_value(&temp)]))]),
        ]);
        deinline(&mut block);
        assert_eq!(block.to_string().matches("helper()").count(), 1, "{block}");

        let mut block = Block(vec![
            helper_decl(&helper, helper_body),
            source(&temp),
            use_temp(vec![Statement::Call(global_call("print", vec![string("present")]))]),
        ]);
        deinline(&mut block);
        assert!(block.to_string().contains("if helper() then"), "{block}");
    }

    #[test]
    fn a_tuple_returned_through_branches_rebuilds_into_its_results() {
        let (value, at) = (local("value"), local("at"));
        let ret = |values: Vec<RValue>| Statement::Return(Return::new(values));
        let find = |of: &RcLocal| RValue::Call(global_call("find", vec![local_value(of)]));
        let sub = |of: &RcLocal, at: &RcLocal| RValue::Call(global_call("sub", vec![local_value(of), local_value(at)]));
        let body = vec![
            assign_local(&at, find(&value), true),
            Statement::If(If::new(local_value(&at), Block(vec![ret(vec![sub(&value, &at), local_value(&at)])]), Block::default())),
            ret(vec![local_value(&value), number(1.0)]),
        ];
        let (lowered, results) = branch_tuple_return(&body, &[value.clone()]).expect("branch tuple");
        assert_eq!(results.len(), 2);
        assert_eq!(results[1], at, "the returned local is the second result");
        assert_eq!(
            Block(lowered).to_string().replace(&results[0].to_string(), "name"),
            "local at = find(value)\nlocal name\n\nif at then\n\tname = sub(value, at)\nelse\n\tname = value\n\tat = 1\nend"
        );

        let helper = local("split");
        let (text, name, position) = (local("text"), local("name"), local("position"));
        let mut empty = Assign::new(vec![LValue::Local(name.clone())], Vec::new());
        empty.prefix = true;
        let mut block = Block(vec![
            helper_decl(&helper, body.clone()),
            assign_local(&position, find(&text), true),
            empty.into(),
            Statement::If(If::new(
                local_value(&position),
                Block(vec![assign_local(&name, sub(&text, &position), false)]),
                Block(vec![assign_local(&name, local_value(&text), false), assign_local(&position, number(1.0), false)]),
            )),
            Statement::Call(global_call("print", vec![local_value(&name), local_value(&position)])),
        ]);
        if let Statement::Assign(declaration) = &block.0[0]
            && let RValue::Closure(closure) = &declaration.right[0]
        {
            closure.function.lock().parameters = vec![value.clone()];
        }
        deinline(&mut block);
        assert!(block.to_string().contains("local name, position = split(text)"), "{block}");

        let later = vec![
            assign_local(&at, find(&value), true),
            Statement::If(If::new(
                local_value(&at),
                Block(vec![ret(vec![local_value(&at), RValue::Binary(Binary::new(local_value(&at), number(1.0), BinaryOperation::Add))])]),
                Block::default(),
            )),
            ret(vec![number(0.0), local_value(&value)]),
        ];
        let (_, results) = branch_tuple_return(&later, &[value.clone()]).expect("branch tuple");
        assert_ne!(results[0], at);

        let refused = |body: Vec<Statement>| branch_tuple_return(&body, &[value.clone()]).is_none();
        assert!(refused(vec![
            Statement::If(If::new(local_value(&at), Block(vec![ret(vec![number(1.0), number(2.0)])]), Block::default())),
            ret(vec![number(1.0)]),
        ]));
        assert!(refused(vec![Statement::If(If::new(
            local_value(&at),
            Block(vec![ret(vec![number(1.0), number(2.0)])]),
            Block::default(),
        ))]));
        assert!(refused(vec![
            Statement::If(If::new(local_value(&at), Block(vec![ret(vec![number(1.0), find(&value)])]), Block::default())),
            ret(vec![number(1.0), number(2.0)]),
        ]));
    }

    #[test]
    fn a_helper_returning_its_own_locals_matches_its_body() {
        let (a, b) = (local("a"), local("b"));
        let body = vec![
            assign_local(&a, number(1.0), true),
            assign_local(&b, RValue::Table(Table::default()), true),
            Statement::Return(Return::new(vec![local_value(&a), local_value(&b)])),
        ];
        let (rest, returned) = local_tuple_return(&body, &[]).expect("local tuple");
        assert_eq!(rest.len(), 2);
        assert_eq!(returned, vec![a.clone(), b.clone()]);

        let refused = |body: Vec<Statement>| local_tuple_return(&body, &[]).is_none();
        let ret = |values: Vec<RValue>| Statement::Return(Return::new(values));
        assert!(refused(vec![assign_local(&a, number(1.0), true), ret(vec![local_value(&a)])]));
        assert!(refused(vec![assign_local(&a, number(1.0), true), ret(vec![local_value(&a), number(2.0)])]));
        assert!(refused(vec![assign_local(&a, number(1.0), true), ret(vec![local_value(&a), local_value(&b)])]));
        assert!(refused(vec![assign_local(&a, number(1.0), true), ret(vec![local_value(&a), local_value(&a)])]));
        let early = Statement::If(If::new(
            local_value(&local("c")),
            Block(vec![Statement::Return(Return::new(vec![]))]),
            Block::default(),
        ));
        assert!(refused(vec![
            early,
            assign_local(&a, number(1.0), true),
            assign_local(&b, number(2.0), true),
            ret(vec![local_value(&a), local_value(&b)]),
        ]));
        let capturing = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function::default()))),
            upvalues: vec![Upvalue::Ref(a.clone())],
        });
        assert!(refused(vec![
            assign_local(&a, number(1.0), true),
            assign_local(&b, capturing.clone(), true),
            assign_local(&a, number(3.0), false),
            ret(vec![local_value(&b), local_value(&a)]),
        ]));
        assert!(!refused(vec![
            assign_local(&a, number(1.0), true),
            assign_local(&b, capturing, true),
            ret(vec![local_value(&b), local_value(&a)]),
        ]));
    }

    #[test]
    fn a_value_helper_that_falls_off_returns_nil_there() {
        let c = local("c");
        let falls = vec![Statement::If(If::new(local_value(&c), Block(vec![return_one(string("a"))]), Block::default()))];
        let void = vec![Statement::If(If::new(
            local_value(&c),
            Block(vec![return_one(string("a"))]),
            Block(vec![Statement::Return(Return::new(vec![]))]),
        ))];
        for body in [falls, void] {
            assert!(matches!(classify_returns(&body), Some((TKind::Value, true, _))));
            assert_eq!(
                Block(returning_nil(&body)).to_string(),
                "if c then\n\treturn \"a\"\nelse\n\treturn nil\nend"
            );
        }
    }

    #[test]
    fn value_return_inside_loop_is_not_a_terminal_leaf() {
        let cond = local("cond");
        let pred = local("pred");
        let body = vec![
            Statement::While(While::new(
                local_value(&cond),
                Block(vec![
                    Statement::If(If::new(
                        local_value(&pred),
                        Block(vec![return_one(string("a"))]),
                        Block::default(),
                    )),
                    Statement::Break(Break {}),
                ]),
            )),
            return_one(string("b")),
        ];

        let pat = canon(&body);
        assert!(!value_leaf_shape(&pat));
        assert!(matches!(classify_returns(&body), Some((TKind::Value, false, _))));
        assert_eq!(loop_return_split(&pat), Some(0));

        let nested = vec![
            Statement::While(While::new(local_value(&cond), Block(vec![body[0].clone()]))),
            return_one(string("b")),
        ];
        assert!(loop_return_split(&canon(&nested)).is_none());
        assert!(classify_returns(&nested).is_none());
    }

    #[test]
    fn value_guard_return_canonicalizes_to_terminal_leaves() {
        let pred = local("pred");
        let body = vec![
            Statement::If(If::new(
                local_value(&pred),
                Block(vec![return_one(string("a"))]),
                Block::default(),
            )),
            return_one(string("b")),
        ];

        let pat = canon(&body);
        assert!(value_leaf_shape(&pat));
        assert!(matches!(classify_returns(&body), Some((TKind::Value, false, _))));
    }

    #[test]
    fn void_guard_with_prefix_canonicalizes_all_early_returns() {
        let body = vec![
            Statement::If(If::new(
                global("disabled"),
                Block(vec![Statement::Return(Return::default())]),
                Block::default(),
            )),
            print_x(),
            Statement::If(If::new(
                global("created"),
                Block(vec![
                    Statement::Call(Call::new(global("markCreated"), vec![])),
                    Statement::Return(Return::default()),
                ]),
                Block::default(),
            )),
            Statement::If(If::new(
                global("notDestroyed"),
                Block(vec![
                    Statement::If(If::new(
                        global("disconnect"),
                        Block(vec![Statement::Call(Call::new(
                            global("markDisconnect"),
                            vec![],
                        ))]),
                        Block::default(),
                    )),
                    Statement::Return(Return::default()),
                ]),
                Block::default(),
            )),
            Statement::Call(Call::new(global("markDestroyed"), vec![])),
        ];

        let canonical = canon(&body);
        assert!(
            !block_has_return(&canonical),
            "all void early returns should become structured branches:\n{}",
            Block(canonical)
        );
    }

    #[test]
    fn constant_specialized_void_site_refolds_after_verified_partial_evaluation() {
        let debug = local("debug");
        let event = local("event");
        let key = local("key");
        let raw = vec![
            Statement::If(If::new(
                RValue::Unary(Unary::new(local_value(&debug), UnaryOperation::Not)),
                Block(vec![Statement::Return(Return::default())]),
                Block::default(),
            )),
            Statement::Call(Call::new(
                global("emit"),
                vec![local_value(&event), local_value(&key)],
            )),
            Statement::If(If::new(
                RValue::Binary(Binary::new(
                    local_value(&event),
                    string("CREATED"),
                    BinaryOperation::Equal,
                )),
                Block(vec![
                    Statement::Call(Call::new(global("markCreated"), vec![local_value(&key)])),
                    Statement::Return(Return::default()),
                ]),
                Block::default(),
            )),
            Statement::Call(Call::new(global("markOther"), vec![local_value(&key)])),
        ];
        let pat = canon(&raw);
        let mut params = FxHashSet::default();
        params.insert(event.clone());
        params.insert(key.clone());
        let target = Target {
            f_local: local("logEvent"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: raw.len(),
            pat_spine_len: raw.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind: std::mem::discriminant(&pat[0]),
            pat0_anchor_key: stmt_anchor_key(&pat[0]),
            pat,
            params,
            locals: FxHashSet::default(),
            param_order: vec![event, key],
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: true,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };

        let caller_key = local("callerKey");
        let candidate = canon(&[Statement::If(If::new(
            local_value(&debug),
            Block(vec![
                Statement::Call(Call::new(
                    global("emit"),
                    vec![string("OTHER"), local_value(&caller_key)],
                )),
                Statement::Call(Call::new(
                    global("markOther"),
                    vec![local_value(&caller_key)],
                )),
            ]),
            Block::default(),
        ))]);

        let unified = try_unify_site_any(&target, &candidate, None)
            .expect("literal-specialized branch must refold only after exact verification");
        assert_eq!(unified.args.len(), 2);
        assert!(rvalue_exact_eq(&unified.args[0], &string("OTHER")));
        assert!(rvalue_exact_eq(&unified.args[1], &local_value(&caller_key)));

        let mut wrong = candidate.clone();
        let Statement::If(node) = &mut wrong[0] else {
            panic!()
        };
        node.then_block.lock().0[1] = Statement::Call(Call::new(
            global("differentEffect"),
            vec![local_value(&caller_key)],
        ));
        assert!(
            try_unify_site_any(&target, &wrong, None).is_none(),
            "a non-specialization body difference must remain refused"
        );
    }

    #[test]
    fn specialized_site_refuses_repeated_table_identity() {
        let flag = local("flag");
        let value = local("value");
        let raw = vec![Statement::Call(Call::new(
            global("consume"),
            vec![local_value(&flag), local_value(&value), local_value(&value)],
        ))];
        let pat = canon(&raw);
        let mut params = FxHashSet::default();
        params.insert(flag.clone());
        params.insert(value.clone());
        let target = Target {
            f_local: local("consumeTwice"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: raw.len(),
            pat_spine_len: raw.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind: std::mem::discriminant(&pat[0]),
            pat0_anchor_key: stmt_anchor_key(&pat[0]),
            pat,
            params,
            locals: FxHashSet::default(),
            param_order: vec![flag, value],
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: true,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };
        let candidate = canon(&[Statement::Call(Call::new(
            global("consume"),
            vec![
                string("enabled"),
                RValue::Table(Table::default()),
                RValue::Table(Table::default()),
            ],
        ))]);

        assert!(
            try_unify_specialized_site(&target, &candidate, None).is_none(),
            "two fresh tables must never collapse into one reconstructed argument"
        );
    }

    #[test]
    fn vector_equality_is_not_partially_evaluated() {
        let vector = Literal::Vector(1.0, 2.0, 3.0);
        assert_eq!(runtime_literal_equal(&vector, &vector), None);

        let mut expression = RValue::Binary(Binary::new(
            RValue::Literal(vector.clone()),
            RValue::Literal(vector),
            BinaryOperation::Equal,
        ));
        specialize_rvalue(&mut expression, &FxHashMap::default());
        assert!(matches!(expression, RValue::Binary(_)));
    }

    #[test]
    fn statement_deinline_refuses_metamethod_risk_argument() {
        let parameter = local("parameter");
        let raw = vec![
            print_x(),
            Statement::Call(Call::new(global("consume"), vec![local_value(&parameter)])),
        ];
        let pat = canon(&raw);
        let mut params = FxHashSet::default();
        params.insert(parameter.clone());
        let target = Target {
            f_local: local("effectThenConsume"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: raw.len(),
            pat_spine_len: raw.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind: std::mem::discriminant(&pat[0]),
            pat0_anchor_key: stmt_anchor_key(&pat[0]),
            pat,
            params,
            locals: FxHashSet::default(),
            param_order: vec![parameter],
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };
        let left = local("left");
        let right = local("right");
        let candidate = canon(&[
            print_x(),
            Statement::Call(Call::new(
                global("consume"),
                vec![RValue::Binary(Binary::new(
                    local_value(&left),
                    local_value(&right),
                    BinaryOperation::Add,
                ))],
            )),
        ]);

        assert!(
            try_unify_site(&target, &candidate, None).is_none(),
            "moving a potentially metamethod-backed operator before print is unsound"
        );
    }

    #[test]
    fn loop_return_cps_site_requires_exact_caller_continuation() {
        let frames = local("frames");
        let frame = local("frame");
        let existing = local("existing");
        let loop_guard = Statement::If(If::new(
            RValue::Binary(Binary::new(
                local_value(&existing),
                local_value(&frame),
                BinaryOperation::Equal,
            )),
            Block(vec![Statement::Return(Return::default())]),
            Block::default(),
        ));
        let raw = vec![Statement::If(If::new(
            local_value(&frame),
            Block(vec![
                Statement::GenericFor(GenericFor::new(
                    vec![existing.clone()],
                    vec![local_value(&frames)],
                    Block(vec![loop_guard]),
                )),
                Statement::Call(Call::new(
                    global("insertFrame"),
                    vec![local_value(&frames), local_value(&frame)],
                )),
            ]),
            Block::default(),
        ))];
        let pat = canon(&raw);
        let mut params = FxHashSet::default();
        params.insert(frame.clone());
        let mut locals = FxHashSet::default();
        collect_declared_locals(&pat, &mut locals);
        let target = Target {
            f_local: local("addFrame"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: raw.len(),
            pat_spine_len: raw.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind: std::mem::discriminant(&pat[0]),
            pat0_anchor_key: stmt_anchor_key(&pat[0]),
            pat,
            params,
            locals,
            param_order: vec![frame],
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: true,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };

        let actual = local("actual");
        let caller_existing = local("callerExisting");
        let continuation = vec![
            Statement::Call(Call::new(global("afterHelper"), vec![local_value(&actual)])),
            Statement::Return(Return::default()),
        ];
        let mut loop_body = vec![Statement::If(If::new(
            RValue::Binary(Binary::new(
                local_value(&caller_existing),
                local_value(&actual),
                BinaryOperation::NotEqual,
            )),
            Block(vec![Statement::Continue(crate::Continue {})]),
            Block::default(),
        ))];
        loop_body.extend(continuation.clone());
        let mut normal_path = vec![
            Statement::GenericFor(GenericFor::new(
                vec![caller_existing.clone()],
                vec![local_value(&frames)],
                Block(loop_body),
            )),
            Statement::Call(Call::new(
                global("insertFrame"),
                vec![local_value(&frames), local_value(&actual)],
            )),
        ];
        normal_path.extend(continuation.clone());
        let window = vec![Statement::If(If::new(local_value(&actual), Block(normal_path), Block::default()))];
        let candidate = canon(&window);

        let unified = try_unify_cps_site(&target, &window, &candidate, &continuation, None)
            .expect("verified cloned continuation should recover the loop-return helper");
        assert!(rvalue_exact_eq(&unified.args[0], &local_value(&actual)));

        let structured_loop_body = vec![Statement::If(If::new(
            RValue::Binary(Binary::new(
                local_value(&caller_existing),
                local_value(&actual),
                BinaryOperation::Equal,
            )),
            Block(continuation.clone()),
            Block::default(),
        ))];
        let mut structured_normal_path = vec![
            Statement::GenericFor(GenericFor::new(
                vec![caller_existing],
                vec![local_value(&frames)],
                Block(structured_loop_body),
            )),
            Statement::Call(Call::new(
                global("insertFrame"),
                vec![local_value(&frames), local_value(&actual)],
            )),
        ];
        structured_normal_path.extend(continuation.clone());
        let structured_window =
            vec![Statement::If(If::new(local_value(&actual), Block(structured_normal_path), Block::default()))];
        let structured_candidate = canon(&structured_window);
        let structured = try_unify_cps_site(&target, &structured_window, &structured_candidate, &continuation, None)
            .expect("pre-guard-continue structured loop exit should also refold");
        assert!(rvalue_exact_eq(&structured.args[0], &local_value(&actual)));

        let wrong_continuation = vec![
            Statement::Call(Call::new(
                global("differentAfter"),
                vec![local_value(&actual)],
            )),
            Statement::Return(Return::default()),
        ];
        assert!(
            try_unify_cps_site(&target, &window, &candidate, &wrong_continuation, None).is_none(),
            "a different caller continuation must refuse CPS refolding"
        );
    }

    #[test]
    fn cps_continuation_is_only_accepted_at_true_tail_positions() {
        let target = void_target(vec![print_x()], FxHashSet::default());
        let continuation = vec![
            Statement::Call(Call::new(global("after"), Vec::new())),
            Statement::Return(Return::default()),
        ];
        let pattern = vec![
            Statement::If(If::new(
                RValue::Literal(Literal::Boolean(true)),
                Block(vec![Statement::Call(Call::new(
                    global("inside"),
                    Vec::new(),
                ))]),
                Block::default(),
            )),
            Statement::Call(Call::new(global("laterInCallee"), Vec::new())),
        ];
        let mut nested = vec![Statement::Call(Call::new(global("inside"), Vec::new()))];
        nested.extend(continuation.clone());
        let candidate = vec![
            Statement::If(If::new(
                RValue::Literal(Literal::Boolean(true)),
                Block(nested),
                Block::default(),
            )),
            Statement::Call(Call::new(global("laterInCallee"), Vec::new())),
        ];

        assert!(!cps_unify_block(
            &target,
            &pattern,
            &candidate,
            &continuation,
            true,
            &mut Bindings::default(),
        ));
    }

    #[test]
    fn cps_exact_loop_return_cannot_skip_caller_continuation() {
        let target = void_target(vec![print_x()], FxHashSet::default());
        let continuation = vec![Statement::Return(Return::default())];
        let pattern = vec![Statement::While(While::new(
            RValue::Literal(Literal::Boolean(true)),
            Block(vec![Statement::Return(Return::default())]),
        ))];
        let candidate = canon(&pattern);

        assert!(!cps_unify_block(
            &target,
            &pattern,
            &candidate,
            &continuation,
            true,
            &mut Bindings::default(),
        ));
    }

    #[test]
    fn cps_exact_repeat_return_cannot_skip_caller_continuation() {
        let target = void_target(vec![print_x()], FxHashSet::default());
        let continuation = vec![Statement::Return(Return::default())];
        let pattern = vec![Statement::Repeat(Repeat::new(
            RValue::Literal(Literal::Boolean(false)),
            Block(vec![Statement::Return(Return::default())]),
        ))];
        let candidate = canon(&pattern);

        assert!(!cps_unify_block(
            &target,
            &pattern,
            &candidate,
            &continuation,
            true,
            &mut Bindings::default(),
        ));
    }

    #[test]
    fn cps_continuation_requires_return_not_loop_control() {
        assert!(!sequence_has_return_tail(&[Statement::Break(Break {})]));
        assert!(!sequence_has_return_tail(&[Statement::Continue(
            crate::Continue {},
        )]));
        assert!(sequence_has_return_tail(&[Statement::Return(
            Return::default(),
        )]));

        let mixed = vec![
            Statement::If(If::new(
                RValue::Literal(Literal::Boolean(true)),
                Block(vec![Statement::Break(Break {})]),
                Block::default(),
            )),
            Statement::Return(Return::default()),
        ];
        assert!(sequence_has_return_tail(&mixed));
        assert!(has_depth_zero_loop_control(&mixed, 0));
    }

    #[test]
    fn call_leaf_is_an_admissible_value_leaf_p7a() {
        let c = local("c");
        let body = vec![Statement::If(If::new(
            local_value(&c),
            Block(vec![return_one(RValue::Call(Call::new(
                global("g"),
                vec![local_value(&c)],
            )))]),
            Block(vec![return_one(RValue::Literal(Literal::Nil))]),
        ))];
        let pat = canon(&body);
        assert!(value_leaf_shape(&pat), "call leaf must be admissible");
        assert!(matches!(classify_returns(&body), Some((TKind::Value, false, _))));
    }

    #[test]
    fn vararg_and_multivalue_leaves_still_refused_p7a() {
        let vararg_body = vec![Statement::Return(Return::new(vec![RValue::VarArg(
            crate::VarArg,
        )]))];
        assert!(
            classify_returns(&vararg_body).is_none(),
            "a bare vararg return must stay refused"
        );

        let multi_body = vec![Statement::Return(Return::new(vec![
            string("a"),
            string("b"),
        ]))];
        assert!(
            classify_returns(&multi_body).is_none(),
            "a 2-value return must stay refused"
        );
    }

    #[test]
    fn anchor_gate_refuses_trivial_body_p3() {
        let x = local("x");
        let trivial = canon(&[return_one(add_one(&x))]);
        assert!(
            anchors_in_block(&trivial) < 2,
            "a trivial add-one helper must stay below the anchor floor"
        );
    }

    #[test]
    fn injectivity_two_locals_one_caller_refused_p12() {
        let a = local("a");
        let b = local("b");
        let mut locals = FxHashSet::default();
        locals.insert(a.clone());
        locals.insert(b.clone());
        let pat = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(&a)])),
            Statement::Call(Call::new(global("print"), vec![local_value(&b)])),
        ];
        let t = void_target(pat, locals);

        let c = local("c");
        let cand = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
        ];
        assert!(
            try_unify_site(&t, &cand, None).is_none(),
            "two callee locals mapping to one caller local must be refused"
        );
    }

    #[test]
    fn whole_body_wrapper_refused_p11a() {
        let pat = vec![print_x(), Statement::Call(Call::new(global("foo"), vec![]))];
        let t = void_target(pat, FxHashSet::default());
        let cand = vec![print_x(), Statement::Call(Call::new(global("foo"), vec![]))];
        let mut canon_cache = CanonCache::default();

        assert!(
            match_void(&cand, 0, &t, false, true, &[], false, &mut Liveness::default(), &mut canon_cache, None).is_none(),
            "replacing a function's entire body with one call must be refused"
        );
        assert!(
            match_void(&cand, 0, &t, false, false, &[], false, &mut Liveness::default(), &mut canon_cache, None).is_some(),
            "the same region matches when it is not the whole body"
        );
    }

    #[test]
    fn mutable_param_accumulator_refused_p8() {
        let p = local("p");
        let math_max = |v: RValue| {
            RValue::Call(Call::new(
                RValue::Index(Index::new(global("math"), string("max"))),
                vec![v, number(0.0)],
            ))
        };
        let pat = canon(&[
            assign_local(&p, math_max(local_value(&p)), false),
            return_one(local_value(&p)),
        ]);
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let pat0_anchor_key = stmt_anchor_key(&pat[0]);
        let mut params = FxHashSet::default();
        params.insert(p.clone());
        let t = Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Value,
            pat_raw_len: 2,
            pat_spine_len: 2,
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtPrefix,
            prefix_len: 1,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params,
            locals: FxHashSet::default(),
            param_order: vec![p.clone()],
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };

        let arg = local("arg");
        let v = local("v");
        let cand = vec![
            assign_local(&arg, math_max(local_value(&arg)), false),
            init_less_decl(&v),
            assign_local(&v, local_value(&arg), false),
            print_x(),
        ];
        assert!(
            match_value_prefixed(&cand, 0, &t, None, false, &mut Liveness::default(), usize::MAX).is_none(),
            "an in-place accumulator with a param-LHS must not de-inline"
        );
    }

    #[test]
    fn void_region_with_two_interposed_trivia_matches_f2() {
        let mk = || Statement::Empty(Empty {});
        let call = |s: &str| Statement::Call(Call::new(global("print"), vec![string(s)]));
        let pat = vec![call("a"), call("b"), call("c")];
        let t = void_target(pat, FxHashSet::default());
        let cand = vec![
            call("a"),
            mk(),
            call("b"),
            mk(),
            call("c"),
            print_x(),
        ];
        let mut canon_cache = CanonCache::default();
        let hit = match_void(&cand, 0, &t, false, false, &[], false, &mut Liveness::default(), &mut canon_cache, None)
            .expect("two interposed trivia must not exceed the effective window ceiling");
        assert_eq!(
            hit.consume, 5,
            "window spans the 3 calls + 2 interior trivia"
        );
    }

    fn unused_param_void_target(
        param_order: Vec<RcLocal>,
        read: &RcLocal,
        unread: &[RcLocal],
    ) -> Target {
        let pat = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(read)])),
            Statement::Call(Call::new(global("print"), vec![local_value(read)])),
        ];
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let pat0_anchor_key = stmt_anchor_key(&pat[0]);
        let params: FxHashSet<RcLocal> = param_order.iter().cloned().collect();
        let unread_set: FxHashSet<RcLocal> = unread.iter().cloned().collect();
        Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: pat.len(),
            pat_spine_len: tail_spine_len(&pat),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params,
            locals: FxHashSet::default(),
            param_order,
            written_params: Vec::new(),
            unread: unread_set,
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        }
    }

    #[test]
    fn unused_trailing_param_de_inlines_with_trimmed_arg_f6a() {
        let a = local("a");
        let unused = local("u");
        let t = unused_param_void_target(vec![a.clone(), unused.clone()], &a, &[unused.clone()]);
        let c = local("c");
        let cand = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
        ];
        let u = try_unify_site(&t, &cand, None).expect("unused trailing param must not block de-inline");
        assert_eq!(
            u.args.len(),
            1,
            "trailing nil for the unused param is trimmed"
        );
        assert!(matches!(&u.args[0], RValue::Local(l) if l == &c));
    }

    #[test]
    fn unused_interior_param_de_inlines_with_nil_f6a() {
        let unused = local("u");
        let b = local("b");
        let t = unused_param_void_target(vec![unused.clone(), b.clone()], &b, &[unused.clone()]);
        let c = local("c");
        let cand = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
        ];
        let u = try_unify_site(&t, &cand, None).expect("interior unused param must not block de-inline");
        assert_eq!(u.args.len(), 2);
        assert!(
            matches!(&u.args[0], RValue::Literal(Literal::Nil)),
            "interior unused param -> nil placeholder"
        );
        assert!(matches!(&u.args[1], RValue::Local(l) if l == &c));
    }

    #[test]
    fn read_param_that_fails_to_bind_still_refused_f6a() {
        let a = local("a");
        let t = unused_param_void_target(vec![a.clone()], &a, &[]);
        let c = local("c");
        let d = local("d");
        let cand = vec![
            Statement::Call(Call::new(global("print"), vec![local_value(&c)])),
            Statement::Call(Call::new(global("print"), vec![local_value(&d)])),
        ];
        assert!(
            try_unify_site(&t, &cand, None).is_none(),
            "a read param with inconsistent bindings must refuse, never default to nil"
        );
    }

    fn boolean(b: bool) -> RValue {
        RValue::Literal(Literal::Boolean(b))
    }

    fn field(obj: RValue, name: &str) -> RValue {
        RValue::Index(Index::new(obj, string(name)))
    }

    fn bin(left: RValue, op: BinaryOperation, right: RValue) -> RValue {
        RValue::Binary(Binary::new(left, right, op))
    }

    fn call1(callee: RValue, arg: RValue) -> RValue {
        RValue::Call(Call::new(callee, vec![arg]))
    }

    fn not_rv(v: RValue) -> RValue {
        RValue::Unary(Unary {
            node_origin: Default::default(),
            value: Box::new(v),
            operation: UnaryOperation::Not,
        })
    }

    fn if_stmt(cond: RValue, then_b: Vec<Statement>, else_b: Vec<Statement>) -> Statement {
        Statement::If(If::new(cond, Block(then_b), Block(else_b)))
    }

    fn init_less_decl(l: &RcLocal) -> Statement {
        Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(l.clone())],
            right: vec![],
            prefix: true,
            parallel: false, compound: false,
        })
    }

    fn void_return() -> Statement {
        Statement::Return(Return::default())
    }

    fn value_prefix_target(body: &[Statement]) -> Target {
        let pat = canon(body);
        assert_eq!(pat.len(), 2, "test body must canon to [prefix, branch]");
        assert!(
            matches!(pat[0], Statement::Assign(_)),
            "prefix must be an Assign"
        );
        let mut locals = FxHashSet::default();
        collect_declared_locals(&pat, &mut locals);
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let pat0_anchor_key = stmt_anchor_key(&pat[0]);
        Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Value,
            pat_raw_len: body.len(),
            pat_spine_len: body.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtPrefix,
            prefix_len: 1,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params: FxHashSet::default(),
            locals,
            param_order: Vec::new(),
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        }
    }

    fn value_prefix_target_k(body: &[Statement]) -> Target {
        let pat = canon(body);
        let k = pat.len() - 1;
        assert!(k >= 1, "need at least one prefix statement");
        assert!(
            pat[..k].iter().all(|s| matches!(
                s,
                Statement::Assign(_) | Statement::Call(_) | Statement::MethodCall(_)
            )),
            "prefix statements must be non-branch"
        );
        let mut locals = FxHashSet::default();
        collect_declared_locals(&pat, &mut locals);
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let pat0_anchor_key = stmt_anchor_key(&pat[0]);
        Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Value,
            pat_raw_len: body.len(),
            pat_spine_len: body.len(),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtPrefix,
            prefix_len: k,
            pat0_kind,
            pat0_anchor_key,
            pat,
            params: FxHashSet::default(),
            locals,
            param_order: Vec::new(),
            written_params: Vec::new(),
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        }
    }

    #[test]
    fn afk_value_prefix_guard_flip_matches() {
        let afk = local("afkConfig");
        let place_id = local("placeId");
        let body = vec![
            assign_local(
                &place_id,
                call1(global("tonumber"), field(local_value(&afk), "PlaceId")),
                true,
            ),
            if_stmt(
                bin(
                    field(local_value(&afk), "Enabled"),
                    BinaryOperation::Equal,
                    boolean(false),
                ),
                vec![return_one(boolean(false))],
                vec![],
            ),
            if_stmt(
                bin(
                    local_value(&place_id),
                    BinaryOperation::And,
                    bin(
                        local_value(&place_id),
                        BinaryOperation::GreaterThan,
                        number(0.0),
                    ),
                ),
                vec![return_one(bin(
                    field(global("game"), "PlaceId"),
                    BinaryOperation::Equal,
                    local_value(&place_id),
                ))],
                vec![return_one(bin(
                    field(global("game"), "PlaceId"),
                    BinaryOperation::Equal,
                    number(0.0),
                ))],
            ),
        ];
        let t = value_prefix_target(&body);

        let v = local("v");
        let v2 = local("v2");
        let candidate = vec![
            assign_local(
                &v,
                call1(global("tonumber"), field(local_value(&afk), "PlaceId")),
                true,
            ),
            init_less_decl(&v2),
            if_stmt(
                bin(
                    field(local_value(&afk), "Enabled"),
                    BinaryOperation::Equal,
                    boolean(false),
                ),
                vec![assign_local(&v2, boolean(false), false)],
                vec![if_stmt(
                    bin(
                        local_value(&v),
                        BinaryOperation::And,
                        bin(local_value(&v), BinaryOperation::GreaterThan, number(0.0)),
                    ),
                    vec![assign_local(
                        &v2,
                        bin(
                            field(global("game"), "PlaceId"),
                            BinaryOperation::Equal,
                            local_value(&v),
                        ),
                        false,
                    )],
                    vec![assign_local(
                        &v2,
                        bin(
                            field(global("game"), "PlaceId"),
                            BinaryOperation::Equal,
                            number(0.0),
                        ),
                        false,
                    )],
                )],
            ),
            if_stmt(not_rv(local_value(&v2)), vec![void_return()], vec![]),
        ];

        let hit = match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX)
            .expect("isAfkEnabled prefix + guard-polarity flip should match");
        assert_eq!(hit.consume, 3, "consume prefix + decl + value branch");
        assert_eq!(hit.results, vec![v2]);
        assert!(hit.args.is_empty(), "isAfkEnabled has no parameters");
    }

    #[test]
    fn value_prefix_if_else_matches_without_flip() {
        let obj = local("obj");
        let k = local("k");
        let body = vec![
            assign_local(&k, field(local_value(&obj), "Field"), true),
            if_stmt(
                bin(local_value(&k), BinaryOperation::Equal, number(1.0)),
                vec![return_one(string("a"))],
                vec![return_one(string("b"))],
            ),
        ];
        let t = value_prefix_target(&body);

        let k2 = local("k2");
        let v = local("v");
        let candidate = vec![
            assign_local(&k2, field(local_value(&obj), "Field"), true),
            init_less_decl(&v),
            if_stmt(
                bin(local_value(&k2), BinaryOperation::Equal, number(1.0)),
                vec![assign_local(&v, string("a"), false)],
                vec![assign_local(&v, string("b"), false)],
            ),
            print_x(),
        ];

        let hit = match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX)
            .expect("if/else value prefix should match without a flip");
        assert_eq!(hit.consume, 3);
        assert_eq!(hit.results, vec![v]);
    }

    #[test]
    fn value_leaf_with_prefix_redeclaration_refused_f10a() {
        let obj = local("obj");
        let k = local("k");
        let body = vec![
            assign_local(&k, field(local_value(&obj), "Field"), true),
            if_stmt(
                bin(local_value(&k), BinaryOperation::Equal, number(1.0)),
                vec![return_one(string("a"))],
                vec![return_one(string("b"))],
            ),
        ];
        let t = value_prefix_target(&body);

        let k2 = local("k2");
        let v = local("v");
        let candidate = vec![
            assign_local(&k2, field(local_value(&obj), "Field"), true),
            init_less_decl(&v),
            if_stmt(
                bin(local_value(&k2), BinaryOperation::Equal, number(1.0)),
                vec![assign_local(&v, string("a"), true)],
                vec![assign_local(&v, string("b"), true)],
            ),
            print_x(),
        ];

        assert!(
            match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX).is_none(),
            "a prefix=true result-write leaf must not unify as the result lane (F10a)"
        );
    }

    #[test]
    fn value_prefix_trivia_between_prefix_and_result_decl_still_matches() {
        let obj = local("obj");
        let k = local("k");
        let body = vec![
            assign_local(&k, field(local_value(&obj), "Field"), true),
            if_stmt(
                bin(local_value(&k), BinaryOperation::Equal, number(1.0)),
                vec![return_one(string("a"))],
                vec![return_one(string("b"))],
            ),
        ];
        let t = value_prefix_target(&body);

        let k2 = local("k2");
        let v = local("v");
        let candidate = vec![
            assign_local(&k2, field(local_value(&obj), "Field"), true),
            Statement::Empty(Empty {}),
            init_less_decl(&v),
            if_stmt(
                bin(local_value(&k2), BinaryOperation::Equal, number(1.0)),
                vec![assign_local(&v, string("a"), false)],
                vec![assign_local(&v, string("b"), false)],
            ),
            print_x(),
        ];

        let hit = match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX)
            .expect("interposed trivia must not break the AtPrefix match");
        assert_eq!(hit.consume, 4);
        assert_eq!(hit.results, vec![v]);
    }

    #[test]
    fn value_prefix_k2_matches() {
        let obj = local("obj");
        let a = local("a");
        let b = local("b");
        let body = vec![
            assign_local(&a, field(local_value(&obj), "A"), true),
            assign_local(&b, field(local_value(&obj), "B"), true),
            if_stmt(
                bin(
                    local_value(&a),
                    BinaryOperation::GreaterThan,
                    local_value(&b),
                ),
                vec![return_one(local_value(&a))],
                vec![return_one(local_value(&b))],
            ),
        ];
        let t = value_prefix_target_k(&body);
        assert_eq!(t.prefix_len, 2);

        let a2 = local("a2");
        let b2 = local("b2");
        let v = local("v");
        let candidate = vec![
            assign_local(&a2, field(local_value(&obj), "A"), true),
            assign_local(&b2, field(local_value(&obj), "B"), true),
            init_less_decl(&v),
            if_stmt(
                bin(
                    local_value(&a2),
                    BinaryOperation::GreaterThan,
                    local_value(&b2),
                ),
                vec![assign_local(&v, local_value(&a2), false)],
                vec![assign_local(&v, local_value(&b2), false)],
            ),
            print_x(),
        ];

        let hit = match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX)
            .expect("K==2 value prefix should match");
        assert_eq!(hit.consume, 4);
        assert_eq!(hit.results, vec![v]);
    }

    #[test]
    fn relational_guard_is_polarity_flipped() {
        let obj = local("obj");
        let k = local("k");
        let body = vec![
            assign_local(&k, field(local_value(&obj), "Field"), true),
            if_stmt(
                bin(local_value(&k), BinaryOperation::LessThan, number(0.0)),
                vec![return_one(boolean(false))],
                vec![],
            ),
            return_one(local_value(&k)),
        ];
        let t = value_prefix_target(&body);

        let k2 = local("k2");
        let v = local("v");
        let candidate = vec![
            assign_local(&k2, field(local_value(&obj), "Field"), true),
            init_less_decl(&v),
            if_stmt(
                bin(local_value(&k2), BinaryOperation::LessThan, number(0.0)),
                vec![assign_local(&v, boolean(false), false)],
                vec![assign_local(&v, local_value(&k2), false)],
            ),
            print_x(),
        ];

        let hit = match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX)
            .expect("relational guard condition IS polarity-flipped under P9");
        assert_eq!(hit.consume, 3);
        assert_eq!(hit.results, vec![v]);
    }

    #[test]
    fn flip_with_divergent_leaf_is_refused() {
        let afk = local("afkConfig");
        let place_id = local("placeId");
        let body = vec![
            assign_local(
                &place_id,
                call1(global("tonumber"), field(local_value(&afk), "PlaceId")),
                true,
            ),
            if_stmt(
                bin(
                    field(local_value(&afk), "Enabled"),
                    BinaryOperation::Equal,
                    boolean(false),
                ),
                vec![return_one(boolean(false))],
                vec![],
            ),
            if_stmt(
                bin(
                    local_value(&place_id),
                    BinaryOperation::And,
                    bin(
                        local_value(&place_id),
                        BinaryOperation::GreaterThan,
                        number(0.0),
                    ),
                ),
                vec![return_one(bin(
                    field(global("game"), "PlaceId"),
                    BinaryOperation::Equal,
                    local_value(&place_id),
                ))],
                vec![return_one(bin(
                    field(global("game"), "PlaceId"),
                    BinaryOperation::Equal,
                    number(0.0),
                ))],
            ),
        ];
        let t = value_prefix_target(&body);

        let v = local("v");
        let v2 = local("v2");
        let candidate = vec![
            assign_local(
                &v,
                call1(global("tonumber"), field(local_value(&afk), "PlaceId")),
                true,
            ),
            init_less_decl(&v2),
            if_stmt(
                bin(
                    field(local_value(&afk), "Enabled"),
                    BinaryOperation::Equal,
                    boolean(false),
                ),
                vec![assign_local(&v2, boolean(true), false)],
                vec![if_stmt(
                    bin(
                        local_value(&v),
                        BinaryOperation::And,
                        bin(local_value(&v), BinaryOperation::GreaterThan, number(0.0)),
                    ),
                    vec![assign_local(
                        &v2,
                        bin(
                            field(global("game"), "PlaceId"),
                            BinaryOperation::Equal,
                            local_value(&v),
                        ),
                        false,
                    )],
                    vec![assign_local(
                        &v2,
                        bin(
                            field(global("game"), "PlaceId"),
                            BinaryOperation::Equal,
                            number(0.0),
                        ),
                        false,
                    )],
                )],
            ),
            if_stmt(not_rv(local_value(&v2)), vec![void_return()], vec![]),
        ];

        assert!(
            match_value_prefixed(&candidate, 0, &t, None, false, &mut Liveness::default(), usize::MAX).is_none(),
            "a divergent leaf literal must be refused even when the flip aligns the diamond"
        );
    }

    #[test]
    fn interpolated_constant_strings_go_into_the_text() {
        let text = |value: &str| RValue::Literal(Literal::String(value.as_bytes().to_vec()));
        let format = |template: &str, arguments: Vec<RValue>| crate::MethodCall::new(text(template), "format".to_string(), arguments);
        let x = local("x");
        let folded = interpolated_constants(&format("%* of %%%* (%*)", vec![RValue::Local(x.clone()), text("50%"), RValue::Literal(Literal::Number(1.0))]));
        let Some(RValue::MethodCall(folded)) = folded else { panic!("{folded:?}") };
        assert!(matches!(folded.value.as_ref(), RValue::Literal(Literal::String(t)) if t == b"%* of %%50%% (%*)"));
        assert_eq!(folded.arguments.len(), 2);
        assert!(matches!(interpolated_constants(&format("a%*b%%", vec![text("c")])), Some(RValue::Literal(Literal::String(t))) if t == b"acb%"));
        let holes = interpolation_holes(&format("#%* to %* (%*)", vec![RValue::Local(x.clone()), RValue::Local(x.clone()), RValue::Local(x.clone())]),
            &format("#%* to spr.stop (50%% off)", vec![RValue::Literal(Literal::Number(1.0))])).expect("aligned");
        assert_eq!(holes, vec![None, Some(b"spr.stop".to_vec()), Some(b"50% off".to_vec())]);
    }

    #[test]
    fn rvalue_exact_eq_signed_zero_and_nan() {
        assert!(!rvalue_exact_eq(&number(0.0), &number(-0.0)));
        assert!(rvalue_exact_eq(&number(0.0), &number(0.0)));
        assert!(rvalue_exact_eq(&number(f64::NAN), &number(f64::NAN)));
        assert!(!rvalue_exact_eq(
            &bin(number(1.0), BinaryOperation::Add, number(0.0)),
            &bin(number(1.0), BinaryOperation::Add, number(-0.0)),
        ));
    }

    #[test]
    fn call_matching_retains_native_paths_and_required_callee_grouping() {
        let params = FxHashSet::default();
        let locals = FxHashSet::default();
        let ctx = MatchCtx { params: &params, locals: &locals, captures: None, fold: None, statement: true };
        let call = |flags: u8| {
            let mut call = Call::new(Index::new(global("Vector3"), string("new")).into(), vec![number(1.0), number(2.0), number(3.0)]);
            call.builtin_fastcall = (flags & 1 != 0).then_some((54, 2));
            call.group_callee = flags & 2 != 0;
            call
        };
        for left in 0..4 {
            for right in 0..4 {
                assert_eq!(unify_call(&ctx, &call(left), &call(right), &mut Bindings::default()).is_ok(), left == right);
                for scalar in [false, true] {
                    let value = |flags| if scalar { RValue::Select(Select::Call(call(flags))) } else { RValue::Call(call(flags)) };
                    let (left_value, right_value) = (value(left), value(right));
                    assert_eq!(rvalue_exact_eq(&left_value, &right_value), left == right);
                    assert_eq!(unify_rvalue(&ctx, &left_value, &right_value, &mut Bindings::default()).is_ok(), left == right);
                }
            }
        }
    }

    #[test]
    fn value_tail_signed_zero_returns_refused() {
        let body = vec![if_stmt(
            local_value(&local("pred")),
            vec![return_one(number(0.0))],
            vec![],
        )];
        assert!(!all_returns_are(&body, &number(-0.0)));
        assert!(all_returns_are(&body, &number(0.0)));
    }

    #[test]
    fn repeated_identity_arg_refused_local_ok() {
        let p = local("p");
        let mut params = FxHashSet::default();
        params.insert(p.clone());
        let locals = FxHashSet::default();
        let ctx = MatchCtx {
            params: &params,
            locals: &locals,
            captures: None,
            fold: None,
            statement: true,
        };

        let mut b = Bindings::default();
        assert!(
            unify_rvalue(
                &ctx,
                &local_value(&p),
                &RValue::Table(Table::default()),
                &mut b
            )
            .is_ok()
        );
        assert!(
            unify_rvalue(
                &ctx,
                &local_value(&p),
                &RValue::Table(Table::default()),
                &mut b
            )
            .is_err(),
            "two distinct `{{}}` arguments must not be shared across param occurrences"
        );

        let x = local("x");
        let mut b2 = Bindings::default();
        assert!(unify_rvalue(&ctx, &local_value(&p), &local_value(&x), &mut b2).is_ok());
        assert!(unify_rvalue(&ctx, &local_value(&p), &local_value(&x), &mut b2).is_ok());
    }

    #[test]
    fn body_unsafe_sees_closure_inside_if_expression() {
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function::default()))),
            upvalues: Vec::new(),
        });
        let unsafe_body = vec![Statement::Return(Return::new(vec![RValue::IfExpression(
            crate::IfExpression::new(local_value(&local("c")), closure, boolean(false)),
        )]))];
        assert!(body_unsafe(&unsafe_body));

        let safe_body = vec![Statement::Return(Return::new(vec![RValue::IfExpression(
            crate::IfExpression::new(local_value(&local("c")), number(1.0), boolean(false)),
        )]))];
        assert!(!body_unsafe(&safe_body));
    }

    #[test]
    fn bytecode_closure_unifies_by_proto_capture_mode_and_mapping() {
        let parameter = local("parameter");
        let argument = local("argument");
        let make = |proto, upvalue| Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function {
                bytecode_proto_id: Some(proto),
                ..Function::default()
            }))),
            upvalues: vec![upvalue],
        };
        let pattern = RValue::Closure(make(41, Upvalue::Copy(parameter.clone())));
        let candidate = RValue::Closure(make(41, Upvalue::Copy(argument.clone())));
        let mut params = FxHashSet::default();
        params.insert(parameter.clone());
        let locals = FxHashSet::default();
        let ctx = MatchCtx {
            params: &params,
            locals: &locals,
            captures: None,
            fold: None,
            statement: true,
        };
        let mut bindings = Bindings::default();

        unify_rvalue(&ctx, &pattern, &candidate, &mut bindings)
            .expect("same bytecode proto and Copy capture must unify");
        assert!(rvalue_exact_eq(
            bindings.params.get(&parameter).unwrap(),
            &local_value(&argument)
        ));

        let wrong_mode = RValue::Closure(make(41, Upvalue::Ref(argument.clone())));
        assert!(unify_rvalue(&ctx, &pattern, &wrong_mode, &mut Bindings::default()).is_err());

        let wrong_proto = RValue::Closure(make(42, Upvalue::Copy(argument)));
        assert!(unify_rvalue(&ctx, &pattern, &wrong_proto, &mut Bindings::default()).is_err());
    }

    #[test]
    fn body_unsafe_allows_only_bytecode_proven_nested_closures() {
        let callback = |proto| {
            RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(Function {
                    bytecode_proto_id: proto,
                    ..Function::default()
                }))),
                upvalues: Vec::new(),
            })
        };
        let body = |value| vec![Statement::Call(Call::new(global("spawn"), vec![value]))];

        assert!(!body_unsafe(&body(callback(Some(7)))));
        assert!(body_unsafe(&body(callback(None))));
    }

    fn collapse_in_chunk(s: &Statement, v: &RcLocal, call: &RValue, single_valued: &FxHashSet<RcLocal>, stable: bool) -> Option<Statement> {
        let captures = if stable {
            crate::deinline_safety::CaptureSafety::default()
        } else {
            crate::deinline_safety::CaptureSafety::exhausted_for_tests()
        };
        collapse_use(s, v, call, &Collapse { single_valued, captures: &captures, function: None, holders: None })
    }

    #[test]
    fn collapse_refuses_indexed_lhs_keeps_local_lhs() {
        let v = local("v");
        let t = local("t");
        let call = call1(global("f"), number(1.0));

        let indexed = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Index(Index::new(local_value(&t), string("field")))],
            right: vec![local_value(&v)],
            prefix: false,
            parallel: false, compound: false,
        });
        let empty = FxHashSet::default();
        assert!(collapse_in_chunk(&indexed, &v, &call, &empty, false).is_none());
        match collapse_in_chunk(&indexed, &v, &call, &empty, true).expect("a stable address collapses") {
            Statement::Assign(a) => assert!(matches!(a.right[0], RValue::Call(_)) && matches!(a.left[0], LValue::Index(_))),
            _ => panic!("expected an Assign"),
        }
        let two = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Index(Index::new(local_value(&t), string("field"))), LValue::Local(local("w"))],
            right: vec![local_value(&v)],
            prefix: false,
            parallel: false, compound: false,
        });
        let proven: FxHashSet<RcLocal> = [local("f")].into_iter().collect();
        assert!(collapse_in_chunk(&two, &v, &call, &proven, true).is_none());

        let x = local("x");
        let local_lhs = assign_local(&x, local_value(&v), false);
        match collapse_in_chunk(&local_lhs, &v, &call, &empty, false).expect("local LHS must collapse") {
            Statement::Assign(a) => assert!(matches!(a.right[0], RValue::Call(_))),
            _ => panic!("expected an Assign"),
        }
    }

    #[test]
    fn multivalue_helper_not_spread_into_multivalue_context_p7a() {
        let helper = local("helper");
        let v = local("v");
        let call = call1(local_value(&helper), number(1.0));
        let mut proven = FxHashSet::default();
        proven.insert(helper.clone());
        let unknown = FxHashSet::default();

        let ret = Statement::Return(Return::new(vec![local_value(&v)]));
        assert!(collapse_in_chunk(&ret, &v, &call, &unknown, false).is_none(), "return v must NOT collapse an unproven helper");
        assert!(collapse_in_chunk(&ret, &v, &call, &proven, false).is_some(), "return v DOES collapse a single-value helper");

        let a = local("a");
        let b = local("b");
        let multi_lhs = Statement::Assign(Assign {
            node_origin: Default::default(),
            left: vec![LValue::Local(a.clone()), LValue::Local(b.clone())],
            right: vec![local_value(&v)],
            prefix: false,
            parallel: false, compound: false,
        });
        assert!(collapse_in_chunk(&multi_lhs, &v, &call, &unknown, false).is_none(), "multi-LHS a,b = v must NOT collapse an unproven helper");

        let x = local("x");
        let single_lhs = assign_local(&x, local_value(&v), false);
        assert!(collapse_in_chunk(&single_lhs, &v, &call, &unknown, false).is_some(), "single-LHS x = v collapses any helper (truncates)");
        let if_v = if_stmt(local_value(&v), vec![print_x()], vec![]);
        assert!(collapse_in_chunk(&if_v, &v, &call, &unknown, false).is_some(), "if v collapses any helper (single-value condition)");
    }

    #[test]
    fn closures_are_equal_only_with_the_same_captures() {
        let function = ByAddress(Arc::new(Mutex::new(Function::default())));
        let (a, b) = (local("a"), local("b"));
        let closure = |upvalue: Upvalue| {
            RValue::Closure(Closure { node_origin: Default::default(), function: function.clone(), upvalues: vec![upvalue] })
        };
        assert!(rvalue_exact_eq(&closure(Upvalue::Copy(a.clone())), &closure(Upvalue::Copy(a.clone()))));
        assert!(!rvalue_exact_eq(&closure(Upvalue::Copy(a.clone())), &closure(Upvalue::Copy(b))));
        assert!(!rvalue_exact_eq(&closure(Upvalue::Copy(a.clone())), &closure(Upvalue::Ref(a))));
    }

    #[test]
    fn a_helper_returning_a_call_is_never_proven_single_valued() {
        let produce = |tag: &str| RValue::Call(Call::new(global("produce"), vec![string(tag)]));
        assert!(!returns_exactly_one(&[Statement::Return(Return::new(vec![produce("tag")]))]));
        let one = RValue::Select(crate::Select::Call(Call::new(global("produce"), vec![string("tag")])));
        assert!(returns_exactly_one(&[Statement::Return(Return::new(vec![one]))]));
        let c = local("c");
        let falls = Statement::If(If::new(local_value(&c), Block(vec![return_one(number(1.0))]), Block::default()));
        assert!(!returns_exactly_one(&[falls]));
        assert!(returns_exactly_one(&[return_one(number(1.0))]));
    }

    #[test]
    fn comments_refuse_a_body_and_canon_drops_empty_trivia() {
        let padded = vec![print_x(), Statement::Empty(Empty {})];
        assert!(!body_unsafe(&padded));

        let real_comment = vec![
            print_x(),
            Statement::Comment(Comment::new(" a real source comment".to_string())),
        ];
        assert!(body_unsafe(&real_comment));

        assert_eq!(canon_top(&padded, true).len(), 1, "Empty dropped by canon_top");
    }

    #[test]
    fn canon_preserves_generic_for_provenance() {
        let origin = ForOrigin {
            prep_pc: 10,
            step_pc: 20,
            body_pc: 21,
            follow_pc: 22,
            prep_kind: ForPrepKind::Generic,
            base_register: 0,
            result_count: 1,
            aux: 1,
            bytecode_version: 6,
            vm_profile: VmProfileId::Luau,
            explicit_nil_args: false,
        };
        let statement = GenericFor {
            res_locals: vec![local("value")],
            right: vec![global("items")],
            block: Arc::new(Mutex::new(Block::default())),
            origin: Some(origin),
        }
        .into();

        let canonical = canon(&[statement]);
        assert_eq!(
            canonical[0]
                .as_generic_for()
                .expect("canonicalization retains the loop")
                .origin,
            Some(origin)
        );
    }

    #[test]
    fn canonical_windows_are_lazy_and_match_the_uncached_form_after_splices() {
        let make = |kind: usize| match kind % 8 {
            0 => Statement::Empty(Empty {}),
            1 => print_x(),
            2 => void_return(),
            3 => return_one(number(1.0)),
            4 => if_stmt(global("condition"), vec![return_one(number(2.0))], vec![]),
            5 => if_stmt(global("condition"), vec![print_x()], vec![print_x()]),
            6 => if_stmt(global("condition"), vec![if_stmt(global("inner"), vec![return_one(number(3.0))], vec![])], vec![]),
            _ => Statement::While(While::new(global("running"), Block(vec![print_x(), void_return()]))),
        };
        for seed in 0..64usize {
            let mut statements: Vec<_> = (0..8).map(|i| make(seed.rotate_right(i as u32) + i)).collect();
            let mut returned_only = CanonCache::default();
            let tail = returned_only.returned(&statements, 6);
            assert_eq!(format!("{:?}", &*tail), format!("{:?}", canon(&statements[6..])));
            assert_eq!(returned_only.returned_nodes(&statements[6..]), statements[6..].iter().map(dbg_stmt_node_count).sum::<usize>());
            assert!(returned_only.middle.is_none() && returned_only.last.is_empty() && returned_only.nodes.is_empty(),
                "a returned suffix must not normalize or count the unrelated prefix");
            let mut cache = CanonCache::default();
            let singleton = cache.canonical(&statements, 5, 1);
            assert_eq!(format!("{singleton:?}", singleton = &*singleton), format!("{:?}", canon(&statements[5..6])));
            assert!(cache.middle.is_none(), "a singleton must not normalize unrelated statements");
            for revision in 0..3 {
                let original = format!("{statements:?}");
                for start in 0..statements.len() {
                    cache.clear();
                    for width in 1..=statements.len() - start {
                        let got = cache.canonical(&statements, start, width);
                        let expected = canon(&statements[start..start + width]);
                        assert_eq!(format!("{:?}", &*got), format!("{expected:?}"), "seed={seed} start={start} width={width}");
                    }
                    let first = cache.returned(&statements, start);
                    let again = cache.returned(&statements, start);
                    assert_eq!(cache.returned_nodes(&statements[start..]), statements[start..].iter().map(dbg_stmt_node_count).sum::<usize>());
                    assert!(std::rc::Rc::ptr_eq(&first.statements, &again.statements));
                    assert_eq!(format!("{:?}", &*first), format!("{:?}", canon(&statements[start..])));
                }
                assert_eq!(format!("{statements:?}"), original, "matching must leave the source tree alone");
                let replacement = vec![make(seed + revision), make(seed + revision + 3)];
                statements.splice(2..5, replacement);
                cache.spliced(&statements, 2, 3, 2);
            }
        }
    }

    #[test]
    fn returned_prefix_cache_includes_misses_and_is_invalidated_on_edit() {
        let mut statements = vec![print_x(), return_one(number(1.0))];
        let mut cache = CanonCache::default();
        assert!(cache.returned_prefix(&statements, 0).is_none());
        assert!(matches!(cache.returned_prefix, Some(None)));
        statements[1] = Return::new(vec![number(7.0), number(1.0)]).into();
        cache.spliced(&statements, 1, 1, 1);
        let first = cache.returned_prefix(&statements, 0).unwrap();
        let again = cache.returned_prefix(&statements, 0).unwrap();
        assert!(std::rc::Rc::ptr_eq(&first, &again));
        assert_eq!(first.1, vec![number(7.0)]);
        cache.clear();
        let next = cache.returned_prefix(&statements, 1).unwrap();
        assert_eq!(next.0.len(), 1);
    }

    #[test]
    fn consuming_unguard_matches_reference_shape_origins_and_owners() {
        use crate::{node_origins, Traverse, Upvalue};
        type OriginSnapshot = Option<(Vec<std::sync::Arc<node_origins::Input>>, bool, bool, bool, Option<&'static str>)>;
        fn origin(origin: &node_origins::Origin, out: &mut Vec<OriginSnapshot>) {
            out.push(origin.0.as_ref().map(|data| (data.inputs.clone(), data.inlined,
                data.cloned, data.incomplete, data.synthesized)));
        }
        fn snapshot_value(value: &RValue, tags: &mut Vec<OriginSnapshot>, numbers: &mut Vec<u64>) {
            if let Some(value) = node_origins::value(value) { origin(value, tags); }
            if let RValue::Literal(Literal::Number(value)) = value { numbers.push(value.to_bits()); }
            if let RValue::Closure(closure) = value {
                snapshot(&closure.function.0.lock().body.0, tags, numbers);
            }
            value.visit_rvalues(&mut |value| { snapshot_value(value, tags, numbers); true });
        }
        fn snapshot(statements: &[Statement], tags: &mut Vec<OriginSnapshot>, numbers: &mut Vec<u64>) {
            for statement in statements {
                if let Some(value) = node_origins::statement(statement) { origin(value, tags); }
                for value in stmt_rvalues(statement) { snapshot_value(value, tags, numbers); }
                match statement {
                    Statement::If(node) => {
                        snapshot(&node.then_block.lock().0, tags, numbers);
                        snapshot(&node.else_block.lock().0, tags, numbers);
                    }
                    Statement::While(node) => snapshot(&node.block.lock().0, tags, numbers),
                    Statement::Repeat(node) => snapshot(&node.block.lock().0, tags, numbers),
                    Statement::NumericFor(node) => snapshot(&node.block.lock().0, tags, numbers),
                    Statement::GenericFor(node) => snapshot(&node.block.lock().0, tags, numbers),
                    _ => {}
                }
            }
        }
        fn new_origin(index: &mut usize) -> node_origins::Origin {
            *index += 1;
            let mut origin = node_origins::Origin::input(node_origins::Input {
                function: "unguard_differential".into(), block: *index / 4,
                statement: *index, value: Some(*index % 4),
            });
            let data = origin.0.as_mut().unwrap();
            data.inlined = *index & 1 != 0;
            data.cloned = *index & 2 != 0;
            data.incomplete = *index & 4 != 0;
            if *index & 8 != 0 { data.synthesized = Some("test_origin"); }
            origin
        }
        fn annotate_value(value: &mut RValue, index: &mut usize) {
            if let Some(origin) = node_origins::value_mut(value) { *origin = new_origin(index); }
            if let RValue::Closure(closure) = value {
                annotate(&mut closure.function.0.lock().body.0, index);
            }
            value.visit_rvalues_mut(&mut |value| { annotate_value(value, index); true });
        }
        fn annotate(statements: &mut [Statement], index: &mut usize) {
            for statement in statements {
                if let Some(origin) = node_origins::statement_mut(statement) { *origin = new_origin(index); }
                for value in stmt_rvalues_mut(statement) { annotate_value(value, index); }
                match statement {
                    Statement::If(node) => {
                        annotate(&mut node.then_block.lock().0, index);
                        annotate(&mut node.else_block.lock().0, index);
                    }
                    Statement::While(node) => annotate(&mut node.block.lock().0, index),
                    Statement::Repeat(node) => annotate(&mut node.block.lock().0, index),
                    _ => {}
                }
            }
        }
        let binding = local("value");
        for seed in 0..1024usize {
            let function = Arc::new(Mutex::new(Function {
                bytecode_proto_id: Some(7),
                body: Block(vec![return_one(add_one(&binding))]),
                ..Default::default()
            }));
            let closure = || RValue::Closure(Closure {
                node_origin: Default::default(), function: ByAddress(function.clone()),
                upvalues: vec![Upvalue::Ref(binding.clone()), Upvalue::Copy(binding.clone())],
            });
            let condition = |choice: usize| {
                let comparison: RValue = Binary::new(local_value(&binding),
                    number(f64::from_bits(0x7ff8_0000_0000_1234)),
                    [BinaryOperation::Equal, BinaryOperation::NotEqual,
                        BinaryOperation::LessThan, BinaryOperation::LessThanOrEqual][choice % 4]).into();
                if choice & 4 == 0 { comparison }
                else { Unary::new(comparison, UnaryOperation::Not).into() }
            };
            let mut source = Vec::new();
            let mut choices = seed;
            for at in 0..7 {
                let choice = (choices + at) % 10;
                choices = choices / 7 + 3;
                source.push(match choice {
                    0 => print_x(),
                    1 => Statement::Call(Call::new(global("consume"), vec![closure(), string("a\0\u{ff}7")])),
                    2 => void_return(),
                    3 => return_one(number(-0.0)),
                    4 => if_stmt(condition(seed + at), vec![void_return()], vec![]),
                    5 => if_stmt(condition(seed + at), vec![print_x(), return_one(add_one(&binding))], vec![]),
                    6 => if_stmt(condition(seed + at), vec![return_one(closure())], vec![]),
                    7 => if_stmt(condition(seed + at), vec![void_return()], vec![print_x()]),
                    8 => if_stmt(condition(seed + at), vec![return_one(number(2.0)), print_x()], vec![]),
                    _ => Statement::While(While::new(condition(seed + at), Block(vec![
                        if_stmt(condition(seed), vec![void_return()], vec![]), print_x()]))),
                });
            }
            annotate(&mut source, &mut 0);
            let (mut source_tags, mut source_numbers) = (Vec::new(), Vec::new());
            snapshot(&source, &mut source_tags, &mut source_numbers);
            let actual = unguard(source.clone());
            let shape = format!("{actual:?}");
            let rendered = Block(actual.clone()).to_string();
            let (mut tags, mut numbers) = (Vec::new(), Vec::new());
            snapshot(&actual, &mut tags, &mut numbers);
            let owners = (Arc::count(&binding.0.0), Arc::strong_count(&function));
            drop(actual);
            let expected = unguard_reference(source.clone());
            assert_eq!(format!("{expected:?}"), shape, "seed {seed}: shape");
            assert_eq!(Block(expected.clone()).to_string(), rendered, "seed {seed}: source");
            let (mut expected_tags, mut expected_numbers) = (Vec::new(), Vec::new());
            snapshot(&expected, &mut expected_tags, &mut expected_numbers);
            assert_eq!(expected_tags, tags, "seed {seed}: full origins");
            assert_eq!(expected_numbers, numbers, "seed {seed}: float bits");
            assert_eq!((Arc::count(&binding.0.0), Arc::strong_count(&function)), owners,
                "seed {seed}: local and closure ownership");
            let (mut after_tags, mut after_numbers) = (Vec::new(), Vec::new());
            snapshot(&source, &mut after_tags, &mut after_numbers);
            assert_eq!(after_tags, source_tags, "seed {seed}: shared inputs unchanged");
            assert_eq!(after_numbers, source_numbers);
        }
    }

    #[test]
    fn consuming_unguard_reuses_already_cloned_operand_and_literal_storage() {
        fn storage(statements: &[Statement]) -> Vec<(usize, usize)> {
            statements.iter().map(|statement| {
                let Statement::Call(call) = statement else { unreachable!() };
                let RValue::Literal(Literal::String(bytes)) = &call.arguments[0] else { unreachable!() };
                (call.value.as_ref() as *const RValue as usize, bytes.as_ptr() as usize)
            }).collect()
        }
        for count in [64, 256, 1024] {
            let source: Vec<_> = (0..count).map(|_| Statement::Call(Call::new(
                global("observe"), vec![Literal::String(vec![0xff; 128]).into()]))).collect();
            let prepared = source.clone();
            let before = storage(&prepared);
            assert_eq!(storage(&unguard(prepared)), before);
            let reference_input = source.clone();
            let before = storage(&reference_input);
            let after = storage(&unguard_reference(reference_input));
            assert!(before.iter().zip(&after).all(|(a, b)| a.0 != b.0 && a.1 != b.1));
        }
    }

    #[test]
    fn canon_top_len_mirrors_canon_top_exhaustively() {
        let make = |sym: u8| -> Statement {
            match sym {
                0 => Statement::Empty(Empty {}),
                1 => Statement::Comment(Comment::trailing(" note".to_string())),
                2 => Statement::Comment(Comment::new(" source".to_string())),
                3 => print_x(),
                4 => void_return(),
                5 => return_one(number(1.0)),
                6 => if_stmt(global("c"), vec![void_return()], vec![]),
                7 => if_stmt(global("c"), vec![return_one(number(2.0))], vec![]),
                8 => if_stmt(global("c"), vec![void_return()], vec![print_x()]),
                9 => if_stmt(global("c"), vec![print_x(), void_return()], vec![]),
                10 => if_stmt(global("c"), vec![print_x()], vec![]),
                11 => if_stmt(global("c"), vec![if_stmt(global("d"), vec![return_one(number(3.0))], vec![])], vec![]),
                _ => if_stmt(
                    global("c"),
                    vec![Statement::Return(Return::new(vec![
                        number(1.0),
                        number(2.0),
                    ]))],
                    vec![],
                ),
            }
        };
        const ALPHA: u8 = 13;
        for len in 0..=4usize {
            let mut idx = vec![0u8; len];
            loop {
                let stmts: Vec<Statement> = idx.iter().map(|&s| make(s)).collect();
                for &tail in &[false, true] {
                    assert_eq!(
                        canon_top_len(&stmts, tail),
                        canon_top(&stmts, tail).len(),
                        "canon_top_len mismatch: tail={} seq={:?}",
                        tail,
                        idx
                    );
                }
                if len == 0 {
                    break;
                }
                let mut p = len - 1;
                loop {
                    idx[p] += 1;
                    if idx[p] < ALPHA {
                        break;
                    }
                    idx[p] = 0;
                    if p == 0 {
                        break;
                    }
                    p -= 1;
                }
                if idx.iter().all(|&x| x == 0) {
                    break;
                }
            }
        }
    }

    #[test]
    fn stmt_anchor_key_contract() {
        let recv = local("o");
        let mc = |m: &str| {
            Statement::MethodCall(MethodCall {
                node_origin: Default::default(),
                value: Box::new(local_value(&recv)),
                method: m.to_string(),
                arguments: vec![],
            })
        };
        assert!(stmt_anchor_key(&mc("Foo")).is_some());
        assert_eq!(stmt_anchor_key(&mc("Foo")), stmt_anchor_key(&mc("Foo")));
        assert_ne!(stmt_anchor_key(&mc("Foo")), stmt_anchor_key(&mc("Bar")));

        let gc = |g: &str| Statement::Call(Call::new(global(g), vec![]));
        assert!(stmt_anchor_key(&gc("foo")).is_some());
        assert_ne!(stmt_anchor_key(&gc("foo")), stmt_anchor_key(&gc("bar")));
        assert_ne!(stmt_anchor_key(&mc("foo")), stmt_anchor_key(&gc("foo")));

        assert!(stmt_anchor_key(&Statement::Call(Call::new(local_value(&recv), vec![]))).is_none());
        assert!(stmt_anchor_key(&void_return()).is_none());
        assert!(stmt_anchor_key(&print_x()).is_some());
    }

    fn print_local(l: &RcLocal) -> Statement {
        Statement::Call(Call::new(global("print"), vec![local_value(l)]))
    }

    #[test]
    fn tail_spine_len_counts_lifted_arms() {
        let c = local("c");
        let body = vec![
            print_x(),
            if_stmt(local_value(&c), vec![print_x(), print_x()], vec![]),
            Statement::Return(Return::default()),
        ];
        assert_eq!(tail_spine_len(&body), 3 + 2);
        let nested = vec![if_stmt(
            local_value(&c),
            vec![print_x(), if_stmt(local_value(&c), vec![print_x()], vec![print_x()])],
            vec![],
        )];
        assert_eq!(tail_spine_len(&nested), 1 + 2 + 1 + 1);
    }

    #[test]
    fn void_return_after_statement_makes_it_tail() {
        assert!(continues_with_void_return_only(&[Statement::Return(Return::default())]));
        assert!(continues_with_void_return_only(&[
            Statement::Empty(Empty {}),
            Statement::Return(Return::default()),
        ]));
        assert!(!continues_with_void_return_only(&[]));
        assert!(!continues_with_void_return_only(&[print_x(), Statement::Return(Return::default())]));
        assert!(!continues_with_void_return_only(&[return_one(number(1.0))]));
        assert!(!continues_with_void_return_only(&[Statement::Break(Break {})]));
        let empty = || Statement::Empty(Empty {});
        let void = || Statement::Return(Return::default());
        let blocks = [
            vec![print_x(), empty(), void(), empty()],
            vec![void(), empty(), void()],
            vec![empty(), empty(), print_x()],
            vec![print_x(), return_one(number(1.0)), empty()],
        ];
        for block in blocks {
            let expected: Vec<bool> = (0..block.len()).map(|j| continues_with_void_return_only(&block[j + 1..])).collect();
            assert_eq!(void_return_tails(&block), expected);
        }
    }

    #[test]
    fn arm_tail_ret_requires_every_path_to_return_the_value() {
        let clone = local("clone");
        let c = local("c");
        let window = vec![if_stmt(
            local_value(&c),
            vec![print_x(), return_one(local_value(&clone))],
            vec![return_one(local_value(&clone))],
        )];
        let ret = arm_tail_ret(&window, 0, 1, true).expect("both arms return `clone`");
        assert!(rvalue_exact_eq(&ret, &local_value(&clone)));
        assert!(arm_tail_ret(&window, 0, 1, false).is_none());
        let falls = vec![if_stmt(
            local_value(&c),
            vec![print_x()],
            vec![return_one(local_value(&clone))],
        )];
        assert!(arm_tail_ret(&falls, 0, 1, true).is_none());
        let written = vec![if_stmt(
            local_value(&c),
            vec![assign_local(&clone, number(1.0), false), return_one(local_value(&clone))],
            vec![return_one(local_value(&clone))],
        )];
        assert!(arm_tail_ret(&written, 0, 1, true).is_none());
    }

    #[test]
    fn alias_result_leaves_rewrites_early_result_write() {
        let r = local("result");
        let c = local("c");
        let x = local("x");
        let region = vec![if_stmt(
            local_value(&c),
            vec![
                assign_local(&r, RValue::Call(Call::new(global("create"), vec![])), false),
                print_local(&r),
            ],
            vec![assign_local(&r, local_value(&x), false)],
        )];
        let rewritten = alias_result_leaves(&region, &r, true).expect("then-leaf is the alias shape");
        let Statement::If(f) = &rewritten[0] else {
            panic!()
        };
        let then = f.then_block.lock();
        assert_eq!(then.0.len(), 3);
        let Statement::Assign(decl) = &then.0[0] else {
            panic!()
        };
        assert!(decl.prefix, "the early write becomes a fresh local decl");
        let LValue::Local(t) = &decl.left[0] else {
            panic!()
        };
        assert_ne!(t, &r);
        assert_eq!(count_local_reads(&then.0[1..2], t), 1, "uses are redirected to the temp");
        let Statement::Assign(last) = &then.0[2] else {
            panic!()
        };
        assert!(!last.prefix && matches!(&last.left[0], LValue::Local(l) if l == &r));
        assert_eq!(f.else_block.lock().0.len(), 1);
        let plain = vec![if_stmt(
            local_value(&c),
            vec![assign_local(&r, number(1.0), false)],
            vec![assign_local(&r, local_value(&x), false)],
        )];
        assert!(alias_result_leaves(&plain, &r, true).is_none());
        let read_first = vec![if_stmt(
            local_value(&c),
            vec![print_local(&r), assign_local(&r, number(1.0), false), print_local(&r)],
            vec![assign_local(&r, local_value(&x), false)],
        )];
        assert!(alias_result_leaves(&read_first, &r, true).is_none());
    }

    #[test]
    fn merged_result_keeps_default_on_unwritten_branch() {
        let result = local("result");
        let candidate = local("candidate");
        let condition = local("condition");
        let original = vec![
            assign_local(&result, number(10.0), false),
            assign_local(&candidate, add_one(&result), true),
            if_stmt(local_value(&condition),
                vec![assign_local(&result, local_value(&candidate), false)], vec![]),
        ];
        let before = Block(original.clone()).to_string();
        let rewritten = alias_result_leaves(&original, &result, true).expect("merged default");
        let Statement::Assign(first) = &rewritten[0] else { panic!() };
        assert!(first.prefix);
        let LValue::Local(temp) = &first.left[0] else { panic!() };
        assert_ne!(temp, &result);
        assert_eq!(count_local_reads(&rewritten[1..2], temp), 1);
        assert!(!block_reads_local(&rewritten, &result));
        let Statement::If(branch) = &rewritten[2] else { panic!() };
        let otherwise = branch.else_block.lock();
        assert!(matches!(otherwise.0.as_slice(), [Statement::Assign(assign)]
            if matches!(assign.left.as_slice(), [LValue::Local(local)] if local == &result)
                && matches!(assign.right.as_slice(), [RValue::Local(local)] if local == temp)));
        assert_eq!(Block(original.clone()).to_string(), before, "shared input blocks stay untouched");
        assert!(alias_result_leaves(&original, &result, false).is_none(),
            "a captured result cannot delay its intermediate store");
    }

    #[test]
    fn merged_result_refuses_preexisting_reads_nonterminal_writes_and_loop_exits() {
        let result = local("result");
        let condition = local("condition");
        let tail = if_stmt(local_value(&condition),
            vec![assign_local(&result, number(20.0), false)], vec![]);
        for prefix in [
            vec![print_local(&result), assign_local(&result, number(10.0), false)],
            vec![assign_local(&result, add_one(&result), false)],
            vec![assign_local(&result, number(10.0), false), assign_local(&result, number(11.0), false)],
            vec![assign_local(&result, number(10.0), false),
                if_stmt(local_value(&condition), vec![crate::Continue {}.into()], vec![])],
        ] {
            let mut region = prefix;
            region.push(tail.clone());
            assert!(alias_result_leaves(&region, &result, true).is_none(), "{}", Block(region));
        }
        let mut compound = assign_local(&result, number(10.0), false);
        let Statement::Assign(assign) = &mut compound else { panic!() };
        assign.compound = true;
        assert!(alias_result_leaves(&[compound, tail], &result, true).is_none());
    }

    #[test]
    fn written_param_binds_through_prefix_copy() {
        let p = local("p");
        let v = local("v");
        let pat = canon(&[
            if_stmt(local_value(&p), vec![assign_local(&v, add_one(&v), false)], vec![]),
            print_local(&v),
        ]);
        let pat0_kind = std::mem::discriminant(&pat[0]);
        let mut locals = FxHashSet::default();
        locals.insert(v.clone());
        let t = Target {
            f_local: local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            kind: TKind::Void,
            pat_raw_len: 2,
            pat_spine_len: tail_spine_len(&pat),
            pat_nodes: 1,
            focused: true,
            value_anchor: ValueAnchor::AtResultDecl,
            prefix_len: 0,
            pat0_kind,
            pat0_anchor_key: None,
            pat,
            params: [p.clone()].into_iter().collect(),
            locals,
            param_order: vec![p.clone(), v.clone()],
            written_params: vec![v.clone()],
            unread: FxHashSet::default(),
            leading: std::cell::OnceCell::from(crate::evaluation_order::LeadingReads::default()),
            free_cells: std::cell::OnceCell::from(Vec::new()),
            specializable: false,
            specialized_floor: 0,
            truth_params: Vec::new(),
            type_tested: Default::default(),
            optional_params: Vec::new(),
            specializations: Default::default(),
            through: Default::default(),
            falls_off: false,
            cps_loop_return: false,
            loop_exit_at: None,
            returns: Vec::new(),
            identity_params: Vec::new(),
            discarded: false,
            assigns: false,
            returns_parameter: None,
            single_valued: false,
            hosted: None,
            returns_cell: None,
            inferred: None,
            private_closures: Default::default(),
            orphan: None,
            earlier_body: false,
            proto: None,
            evidence: false,
            hosted_only: false,
            fold: None,
            fold_roots: Vec::new(),
            lines: None,
            own_lines: Default::default(),
            select_truthy: Vec::new(),
            folds_truth: false,
            captures: Default::default(),
            search: Default::default(),
        };
        let q = local("q");
        let l = local("L");
        let body = vec![
            if_stmt(local_value(&q), vec![assign_local(&l, add_one(&l), false)], vec![]),
            print_local(&l),
        ];
        let u = try_unify_site(&t, &canon(&body), None).expect("the written param binds to the site's local");
        assert_eq!(u.args.len(), 2);
        assert!(rvalue_exact_eq(&u.args[0], &local_value(&q)));
        assert!(rvalue_exact_eq(&u.args[1], &local_value(&l)));
        assert!(u.callee_locals.contains(&l), "the copy is a callee temp (must be dead after)");
        let site = |before: Statement| [vec![before], body.clone()].concat();
        let absorbed = |stmts: &[Statement], t: &Target| {
            absorb_arguments(stmts, 1, t, Hit::call(t, 2, u.clone(), Vec::new()), &mut Liveness::default(), false)
        };
        let hit = absorbed(&site(assign_local(&l, number(7.0), true)), &t).expect("the copy is the argument");
        assert_eq!(hit.absorbed, 1);
        assert!(rvalue_exact_eq(&hit.args[1], &number(7.0)));
        let stray = site(assign_local(&local("other"), number(1.0), true));
        let hit = absorbed(&stray, &t).expect("an uncaptured dead local stands for the parameter");
        assert_eq!(hit.absorbed, 0);
        assert!(rvalue_exact_eq(&hit.args[1], &local_value(&l)));
        let reader = Statement::Call(Call::new(
            RValue::Closure(Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(Function { body: Block(vec![print_local(&l)]), ..Function::default() }))),
                upvalues: vec![Upvalue::Ref(l.clone())],
            }),
            vec![],
        ));
        let captured = Target { captures: std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(&Block(vec![reader]))), ..t };
        assert!(absorbed(&stray, &captured).is_none());
    }

    fn helper_target(kind: TKind, body: &[Statement], parameters: &[RcLocal]) -> Target {
        let params: FxHashSet<RcLocal> = parameters.iter().cloned().collect();
        let common = TargetCommon {
            f_local: &local("f"),
            func_ptr: std::ptr::null::<Mutex<Function>>(),
            parameters,
            params: &params,
            written_params: &[],
            unread: &FxHashSet::default(),
            captures: &Default::default(),
            proto: None,
            lines: None,
            own_lines: Default::default(),
        };
        let mut target = common.target(kind, canon(body), body);
        let mut leaves = Vec::new();
        value_leaves(&target.pat, &mut leaves);
        target.identity_params =
            parameters.iter().filter(|p| leaves.iter().any(|leaf| matches!(leaf, RValue::Local(l) if l == *p))).cloned().collect();
        target
    }

    fn method_call(object: RValue, name: &str, arguments: Vec<RValue>) -> RValue {
        RValue::MethodCall(MethodCall { node_origin: Default::default(), value: Box::new(object), method: name.into(), arguments })
    }

    #[test]
    fn a_discard_body_keeps_only_what_luau_evaluates_for_an_unused_result() {
        let (c, x, log) = (local("c"), local("x"), local("log"));
        let insert = Statement::Call(Call::new(global("insert"), vec![local_value(&log), local_value(&x)]));
        let leaf = |value: RValue| Return::new(vec![value]).into();
        let body = vec![
            if_stmt(local_value(&c), vec![leaf(local_value(&x))], vec![]),
            insert.clone(),
            leaf(call1(global("tostring"), local_value(&x))),
        ];
        let discarded = canon(&discard_body(&body).expect("locals and calls have a discard body"));
        let expected = canon(&[
            if_stmt(local_value(&c), vec![void_return()], vec![]),
            insert.clone(),
            Statement::Call(Call::new(global("tostring"), vec![local_value(&x)])),
        ]);
        assert_eq!(format!("{discarded:?}"), format!("{expected:?}"));
        for value in [global("VERSION"), number(1.0), RValue::Literal(Literal::Nil)] {
            assert!(discard_body(&[insert.clone(), leaf(value)]).is_some());
        }
        assert!(discard_body(&[insert.clone(), leaf(field(local_value(&x), "count"))]).is_none());
        let looped = Statement::While(While::new(local_value(&c), Block(vec![leaf(local_value(&x))])));
        assert!(discard_body(&[looped, leaf(local_value(&x))]).is_none());
    }

    #[test]
    fn an_identity_leaf_is_elided_only_through_its_pre_bound_parameter() {
        let (current, candidate) = (local("current"), local("candidate"));
        let score = |l: &RcLocal| field(local_value(l), "score");
        let body = vec![
            if_stmt(bin(score(&candidate), BinaryOperation::GreaterThan, score(&current)), vec![return_one(local_value(&candidate))], vec![]),
            return_one(local_value(&current)),
        ];
        let t = helper_target(TKind::Value, &body, &[current.clone(), candidate.clone()]);
        assert_eq!(t.identity_params, vec![current.clone(), candidate.clone()]);
        let (top, item, other) = (local("top"), local("item"), local("other"));
        let site = canon(&[if_stmt(
            bin(score(&item), BinaryOperation::GreaterThan, score(&top)),
            vec![assign_local(&top, local_value(&item), false)],
            vec![],
        )]);
        let seed = |result: &RcLocal, elide: Option<&RcLocal>| {
            let mut b = Bindings { result: Some(result.clone()), assigned: true, ..Bindings::default() };
            if let Some(param) = elide {
                b.params.insert(param.clone(), local_value(result));
                b.elide = Some(param.clone());
            }
            b
        };
        let u = try_unify_seeded(&t, &site, None, seed(&top, Some(&current))).expect("current stands for top");
        assert!(rvalue_exact_eq(&u.args[0], &local_value(&top)) && rvalue_exact_eq(&u.args[1], &local_value(&item)));
        assert!(try_unify_seeded(&t, &site, None, seed(&top, None)).is_none());
        assert!(try_unify_seeded(&t, &site, None, seed(&top, Some(&candidate))).is_none());
        assert!(try_unify_seeded(&t, &site, None, seed(&other, Some(&current))).is_none());
    }

    #[test]
    fn an_assigned_result_is_written_only_by_its_leaves() {
        let (r, c, x) = (local("r"), local("c"), local("x"));
        let store = |value: RValue| assign_local(&r, value, false);
        assert!(result_writes_are_terminal(&[if_stmt(local_value(&c), vec![store(number(1.0))], vec![])], &r));
        assert!(result_writes_are_terminal(&[print_local(&x), store(local_value(&x))], &r));
        assert!(!result_writes_are_terminal(&[store(number(1.0)), print_local(&r)], &r));
        assert!(!result_writes_are_terminal(&[if_stmt(local_value(&c), vec![store(number(1.0)), print_local(&r)], vec![])], &r));
        assert!(!result_writes_are_terminal(&[store(number(1.0)), if_stmt(local_value(&c), vec![store(number(2.0))], vec![])], &r));
    }

    #[test]
    fn an_argument_temp_that_is_the_result_becomes_its_declaration() {
        let (source, t, e, user) = (local("source"), local("t"), local("e"), local("user"));
        let target = helper_target(TKind::Value, &[return_one(method_call(local_value(&source), "Clone", vec![]))], &[source.clone()]);
        let unified = Unified {
            args: vec![local_value(&t)],
            result: Some(t.clone()),
            callee_locals: FxHashSet::default(),
            returned: Vec::new(),
            inferred: None,
            written: Vec::new(),
            first_moved: None,
        };
        let hit = || Hit { assign: true, ..Hit::call(&target, 1, unified.clone(), vec![t.clone()]) };
        let init = call1(global("make"), local_value(&e));
        let window = assign_local(&t, method_call(local_value(&t), "Clone", vec![]), false);
        let read_after = vec![assign_local(&t, init.clone(), true), window.clone(), print_local(&t)];
        let declared = absorb_arguments(&read_after, 1, &target, hit(), &mut Liveness::default(), false).unwrap();
        assert!(!declared.assign && declared.results == vec![t.clone()] && declared.absorbed == 1);
        assert!(rvalue_exact_eq(&declared.args[0], &init));
        let dead = vec![assign_local(&t, init.clone(), true), window.clone(), print_local(&user)];
        let effects = absorb_arguments(&dead, 1, &target, hit(), &mut Liveness::default(), false).unwrap();
        assert!(!effects.assign && effects.results.is_empty() && effects.absorbed == 1);
        let apart = vec![assign_local(&t, init, true), print_local(&user), window, print_local(&t)];
        let assigned = absorb_arguments(&apart, 2, &target, hit(), &mut Liveness::default(), false).unwrap();
        assert!(assigned.assign && assigned.absorbed == 0 && rvalue_exact_eq(&assigned.args[0], &local_value(&t)));
    }

    #[test]
    fn a_handle_or_a_named_local_the_source_declared_stays_declared() {
        let named = |name: &str, debug: Option<&str>| {
            let local = local(name);
            if let Some(debug) = debug {
                local.0.lock().add_source_binding(crate::SourceBinding {
                    origin: crate::BindingOrigin::DebugLocal { prototype: 0, register: 0, start_pc: 0, end_pc: 9 },
                    name: debug.into(),
                });
            }
            local
        };
        let s = named("s", Some("s"));
        let target = helper_target(TKind::Void, &[print_local(&s)], &[s.clone()]);
        let absorbed = |h: &RcLocal, init: RValue| {
            let unified = Unified {
                args: vec![local_value(h)],
                result: None,
                callee_locals: FxHashSet::default(),
                returned: Vec::new(),
                inferred: None,
                written: Vec::new(),
                first_moved: None,
            };
            let site = vec![assign_local(h, init, true), print_local(h)];
            absorb_arguments(&site, 1, &target, Hit::call(&target, 1, unified, Vec::new()), &mut Liveness::default(), false)
                .unwrap()
                .absorbed
        };
        let service = method_call(global("game"), "GetService", vec![string("Lighting")]);
        let module = call1(global("require"), global("script"));
        let made = call1(global("make"), number(1.0));
        assert_eq!(absorbed(&named("h", None), service), 0);
        assert_eq!(absorbed(&named("h", None), module), 0);
        assert_eq!(absorbed(&named("h", Some("Lighting")), made.clone()), 0);
        assert_eq!(absorbed(&named("h", Some("s")), made.clone()), 1);
        assert_eq!(absorbed(&named("h", None), made), 1);
    }

    #[test]
    fn continue_ending_a_loop_body_is_a_copys_return() {
        let (c, x) = (local("c"), local("x"));
        let continued = vec![if_stmt(local_value(&c), vec![Statement::Continue(crate::Continue {})], vec![]), print_local(&x)];
        let returning = continues_as_returns(&continued).expect("a continue to rewrite");
        let expected = vec![if_stmt(local_value(&c), vec![void_return()], vec![]), print_local(&x)];
        assert_eq!(format!("{returning:?}"), format!("{expected:?}"));
        assert!(continues_as_returns(&[print_local(&x)]).is_none());
        let broken = vec![if_stmt(local_value(&c), vec![Statement::Break(Break {})], vec![Statement::Continue(crate::Continue {})])];
        assert!(continues_as_returns(&broken).is_none());
        let inner = Statement::While(While::new(local_value(&c), Block(vec![Statement::Continue(crate::Continue {})])));
        assert!(continues_as_returns(&[inner.clone()]).is_none());
        let mixed = continues_as_returns(&[inner.clone(), if_stmt(local_value(&c), vec![Statement::Continue(crate::Continue {})], vec![])]).unwrap();
        assert_eq!(format!("{:?}", mixed[0]), format!("{inner:?}"));
    }

    fn helper_with(name: &RcLocal, parameters: &[RcLocal], body: Vec<Statement>) -> Statement {
        let declaration = helper_decl(name, body);
        if let Statement::Assign(assign) = &declaration
            && let RValue::Closure(closure) = &assign.right[0]
        {
            closure.function.lock().parameters = parameters.to_vec();
        }
        declaration
    }

    fn is_callable_body(v: &RcLocal, m: &RcLocal) -> Vec<Statement> {
        let is_type = |name: &str| bin(call1(global("type"), local_value(v)), BinaryOperation::Equal, string(name));
        vec![
            if_stmt(is_type("function"), vec![return_one(boolean(true))], vec![]),
            if_stmt(
                is_type("table"),
                vec![
                    assign_local(m, call1(global("getmetatable"), local_value(v)), true),
                    if_stmt(
                        bin(local_value(m), BinaryOperation::And, field(local_value(m), "call")),
                        vec![return_one(boolean(true))],
                        vec![],
                    ),
                ],
                vec![],
            ),
            return_one(boolean(false)),
        ]
    }

    fn is_callable_copy(first: RValue, x: &RcLocal, m: &RcLocal, r: &RcLocal) -> Statement {
        let mut condition = bin(local_value(m), BinaryOperation::And, field(local_value(m), "call"));
        let select = crate::select_value(&mut condition, boolean(true), boolean(false)).unwrap();
        let is_table = bin(call1(global("type"), local_value(x)), BinaryOperation::Equal, string("table"));
        if_stmt(
            first,
            vec![assign_local(r, boolean(true), false)],
            vec![if_stmt(
                is_table,
                vec![assign_local(m, call1(global("getmetatable"), local_value(x)), true), assign_local(r, select, false)],
                vec![assign_local(r, boolean(false), false)],
            )],
        )
    }

    fn guarded_select_target_and_site() -> (Target, Vec<Statement>, [RcLocal; 5]) {
        let (parameter, argument, m, n, result) =
            (local("parameter"), local("argument"), local("m"), local("n"), local("result"));
        let predicate = |value: &RcLocal| call1(global("predicate"), local_value(value));
        let produce = |value: &RcLocal| call1(global("produce"), local_value(value));
        let touch = |value: &RcLocal| Statement::Call(global_call("touch", vec![local_value(value)]));
        let pattern = vec![
            assign_local(&m, bin(predicate(&parameter), BinaryOperation::And, produce(&parameter)), true),
            if_stmt(local_value(&m), vec![touch(&m), return_one(boolean(true))], vec![return_one(boolean(false))]),
        ];
        let site = vec![if_stmt(predicate(&argument), vec![
            assign_local(&n, produce(&argument), true),
            if_stmt(local_value(&n), vec![touch(&n), assign_local(&result, boolean(true), false)],
                vec![assign_local(&result, boolean(false), false)]),
        ], vec![assign_local(&result, boolean(false), false)])];
        let mut target = value_prefix_target(&pattern);
        target.params.insert(parameter.clone());
        target.param_order = vec![parameter.clone()];
        target.single_valued = true;
        target.pat_nodes = target.pat.iter().map(dbg_stmt_node_count).sum();
        target.captures = std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(
            &Block(target.pat.iter().chain(&site).cloned().collect())));
        (target, site, [parameter, argument, m, n, result])
    }

    #[test]
    fn guarded_select_matches_effects_and_falsy_producers_without_mutating_bodies() {
        for literal in [None, Some(Literal::Nil), Some(Literal::Boolean(false)), Some(Literal::Boolean(true))] {
            let (mut target, mut site, [_, argument, _, n, result]) = guarded_select_target_and_site();
            if let Some(literal) = literal {
                let Statement::Assign(assign) = &mut target.pat[0] else { unreachable!() };
                let RValue::Binary(select) = &mut assign.right[0] else { unreachable!() };
                select.right = Box::new(literal.clone().into());
                let Statement::If(branch) = &mut site[0] else { unreachable!() };
                let mut then = branch.then_block.lock();
                let Statement::Assign(assign) = &mut then[0] else { unreachable!() };
                assign.right[0] = literal.into();
            }
            let before = (format!("{:?}", target.pat), format!("{site:?}"));
            let unified = try_unify_site(&target, &site, None).expect("the guard keeps predicate/producer/touch order");
            assert!(matches!(unified.args.as_slice(), [RValue::Local(read)] if read == &argument));
            assert_eq!(unified.result, Some(result));
            assert!(unified.callee_locals.contains(&n), "caller liveness must still track the removed binder");
            assert_eq!(before, (format!("{:?}", target.pat), format!("{site:?}")));
        }
    }

    #[test]
    fn guarded_select_rejects_unproved_scope_bindings_arms_and_budget() {
        for mode in ["fallthrough", "else_reads_temp", "or", "source_self_read", "site_self_read",
            "source_reassigned", "site_reassigned", "source_copy", "source_ref", "site_copy", "site_ref",
            "parallel", "compound", "site_reassignment", "outer_else", "call_metadata", "incomplete", "budget", "orphan"]
        {
            let (mut target, mut site, [_, _, m, n, _]) = guarded_select_target_and_site();
            let mut extra = Vec::new();
            match mode {
                "fallthrough" | "else_reads_temp" => {
                    let Statement::If(branch) = &target.pat[1] else { unreachable!() };
                    if mode == "fallthrough" { branch.then_block.lock().0.pop(); }
                    else { branch.else_block.lock().0 = vec![return_one(local_value(&m))]; }
                }
                "or" | "source_self_read" | "parallel" | "compound" => {
                    let Statement::Assign(assign) = &mut target.pat[0] else { unreachable!() };
                    if mode == "parallel" { assign.parallel = true; }
                    else if mode == "compound" { assign.compound = true; }
                    else {
                        let RValue::Binary(select) = &mut assign.right[0] else { unreachable!() };
                        if mode == "or" { select.operation = BinaryOperation::Or; }
                        else { select.left = Box::new(local_value(&m)); }
                    }
                }
                "site_self_read" | "site_reassignment" | "outer_else" | "call_metadata" => {
                    let Statement::If(branch) = &mut site[0] else { unreachable!() };
                    match mode {
                        "site_self_read" => branch.condition = local_value(&n),
                        "site_reassignment" => {
                            let mut then = branch.then_block.lock();
                            let Statement::Assign(assign) = &mut then[0] else { unreachable!() };
                            assign.prefix = false;
                        }
                        "outer_else" => {
                            let mut otherwise = branch.else_block.lock();
                            let Statement::Assign(assign) = &mut otherwise[0] else { unreachable!() };
                            assign.right[0] = boolean(true);
                        }
                        _ => {
                            let RValue::Call(call) = &mut branch.condition else { unreachable!() };
                            call.group_callee = true;
                        }
                    }
                }
                "source_reassigned" | "site_reassigned" => extra.push(assign_local(
                    if mode == "source_reassigned" { &m } else { &n }, boolean(false), false)),
                "source_copy" | "source_ref" | "site_copy" | "site_ref" => {
                    let captured = if mode.starts_with("source") { &m } else { &n };
                    extra.push(return_one(Closure {
                        node_origin: Default::default(),
                        function: ByAddress(Arc::new(Mutex::new(Function {
                            body: Block(vec![return_one(local_value(captured))]), ..Function::default()
                        }))),
                        upvalues: vec![if mode.ends_with("copy") { Upvalue::Copy(captured.clone()) } else { Upvalue::Ref(captured.clone()) }],
                    }.into()));
                }
                "budget" => { assert!(!target.search.spend(usize::MAX)); }
                "orphan" => target.orphan = Some(None),
                "incomplete" => {},
                _ => unreachable!(),
            }
            target.captures = std::rc::Rc::new(if mode == "incomplete" {
                crate::deinline_safety::CaptureSafety::exhausted_for_tests()
            } else {
                crate::deinline_safety::CaptureSafety::new(&Block(target.pat.iter().chain(&site).chain(&extra).cloned().collect()))
            });
            let mut bindings = Bindings::default();
            assert!(unify_block(&target, &target.pat, &site, &mut bindings).is_err(), "{mode}");
            assert!(bindings.params.is_empty() && bindings.locals.is_empty() && bindings.result.is_none(), "{mode}: failed fallback leaked bindings");
        }
    }

    #[test]
    fn a_return_after_an_if_with_two_open_ends_closes_both() {
        let (v, m) = (local("value"), local("metatable"));
        let pattern = canon(&is_callable_body(&v, &m));
        assert_eq!(pattern.len(), 1);
        assert!(value_leaf_shape(&pattern), "{pattern:?}");
        assert_eq!(canon_top_len(&is_callable_body(&v, &m), true), 1);
        let plain = vec![if_stmt(global("c"), vec![print_x()], vec![print_x()]), return_one(number(1.0))];
        assert_eq!(canon(&plain).len(), 2);
        assert_eq!(canon_top_len(&plain, true), 2);
    }

    #[test]
    fn a_comparison_before_the_copy_splits_off_as_or() {
        let (helper, v, m) = (local("isCallable"), local("value"), local("metatable"));
        let (x, r, mm) = (local("x"), local("r"), local("mm"));
        let run = |first: RValue| {
            let mut block = Block(vec![
                helper_with(&helper, std::slice::from_ref(&v), is_callable_body(&v, &m)),
                init_less_decl(&r),
                is_callable_copy(first, &x, &mm, &r),
                Statement::Call(global_call("print", vec![local_value(&r)])),
            ]);
            deinline(&mut block);
            block.to_string()
        };
        let is_function = || bin(call1(global("type"), local_value(&x)), BinaryOperation::Equal, string("function"));
        let is_nil = bin(local_value(&x), BinaryOperation::Equal, RValue::Literal(Literal::Nil));
        let output = run(bin(is_nil, BinaryOperation::Or, is_function()));
        assert!(output.contains("print(x == nil or isCallable(x))"), "{output}");
        let output = run(bin(field(global("t"), "flag"), BinaryOperation::Or, is_function()));
        assert!(!output.contains("isCallable(x)"), "{output}");
    }

    #[test]
    fn a_copy_returning_from_its_caller_rebuilds_as_a_return() {
        let (helper, v, m) = (local("isCallable"), local("value"), local("metatable"));
        let (x, mm) = (local("x"), local("mm"));
        let caller = local("check");
        let mut site = vec![Statement::Call(global_call("print", vec![string("start")]))];
        site.extend(is_callable_body(&x, &mm));
        let mut block = Block(vec![
            helper_with(&helper, std::slice::from_ref(&v), is_callable_body(&v, &m)),
            helper_with(&caller, std::slice::from_ref(&x), site),
        ]);
        deinline(&mut block);
        let output = block.to_string();
        assert!(output.contains("return isCallable(x)"), "{output}");
    }

    #[test]
    fn embedded_helper_effects_cannot_move_after_a_lookup_that_runs_code() {
        let (cell, callee) = (local("cell"), local("callee"));
        let import = || field(global("Shared"), "max");
        let capture = return_one(RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function {
                body: Block(vec![return_one(local_value(&cell))]), ..Function::default()
            }))),
            upvalues: vec![Upvalue::Ref(cell.clone())],
        }));
        for prefix in [print_x(), assign_local(&cell, number(9.0), false)] {
            let body = [prefix.clone(), return_one(number(1.0))];
            let mut target = value_prefix_target_k(&body);
            target.captures = std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(&Block(vec![capture.clone(), prefix.clone()])));
            for fetch in [import(), global("handler"), local_value(&callee), field(global("math"), "max"), global("print")] {
                let safe = !matches!(&fetch, RValue::Global(global) if global.0 == b"handler")
                    && !matches!(&fetch, RValue::Index(index) if matches!(&*index.left, RValue::Global(g) if g.0 == b"Shared"));
                let site = [prefix.clone(), return_one(RValue::Call(Call::new(fetch, vec![number(1.0), number(2.0)])))];
                let prefix_site = prefix_may_unify(&target, &site[..1]).expect("matching prefix");
                let hit = match_embedded_value(&site, 0, 1, &target, None, false, &mut Liveness::default(), &prefix_site);
                assert_eq!(hit.is_some(), safe);
            }
        }
        let prefix = assign_local(&cell, number(9.0), false);
        let target = value_prefix_target_k(&[prefix.clone(), return_one(number(1.0))]);
        let site = [prefix, return_one(RValue::Call(Call::new(import(), vec![number(1.0), number(2.0)])))];
        let prefix_site = prefix_may_unify(&target, &site[..1]).unwrap();
        assert!(match_embedded_value(&site, 0, 1, &target, None, false, &mut Liveness::default(), &prefix_site).is_some());

        let saved = local("saved");
        let prefix = assign_local(&saved, local_value(&cell), true);
        let sum = || bin(local_value(&saved), BinaryOperation::Add, local_value(&saved));
        for captured in [false, true] {
            let mut target = value_prefix_target_k(&[prefix.clone(), return_one(sum())]);
            if captured {
                target.captures = std::rc::Rc::new(crate::deinline_safety::CaptureSafety::new(&Block(vec![capture.clone()])));
            }
            let site = [prefix.clone(), return_one(RValue::Call(Call::new(import(), vec![sum(), number(2.0)])))];
            let prefix_site = prefix_may_unify(&target, &site[..1]).unwrap();
            assert_eq!(match_embedded_value(&site, 0, 1, &target, None, false, &mut Liveness::default(), &prefix_site).is_some(), !captured);
        }
    }

    #[test]
    fn a_copy_evaluated_in_place_rebuilds_there() {
        let (helper, player) = (local("getCharacter"), local("player"));
        let character = || bin(local_value(&player), BinaryOperation::And, field(local_value(&player), "Character"));
        let mut block = Block(vec![
            assign_local(&player, global("LocalPlayer"), true),
            helper_with(&helper, &[], vec![return_one(character())]),
            Statement::Call(global_call("print", vec![string("x"), character()])),
        ]);
        deinline(&mut block);
        let output = block.to_string();
        assert!(output.contains("print(\"x\", getCharacter())"), "{output}");
    }

    #[test]
    fn a_call_taking_all_results_is_no_copy_of_a_helper_returning_a_call() {
        let (helper, s, x) = (local("shout"), local("s"), local("x"));
        let shouted = |of: &RcLocal| RValue::Call(global_call("rep", vec![field(local_value(of), "name"), number(2.0), string("!")]));
        let run = |arguments: Vec<RValue>| {
            let mut block = Block(vec![
                assign_local(&x, global("input"), true),
                helper_with(&helper, std::slice::from_ref(&s), vec![return_one(shouted(&s))]),
                Statement::Call(global_call("print", arguments)),
            ]);
            deinline(&mut block);
            block.to_string()
        };
        let output = run(vec![shouted(&x), number(1.0)]);
        assert!(output.contains("print(shout(x), 1)"), "{output}");
        let output = run(vec![number(1.0), shouted(&x)]);
        assert!(output.contains("print(1, rep(x.name, 2, \"!\"))"), "{output}");
    }

    fn helper_with_params(name: &RcLocal, parameters: Vec<RcLocal>, body: Vec<Statement>) -> Statement {
        let declaration = helper_decl(name, body);
        if let Statement::Assign(assign) = &declaration
            && let RValue::Closure(closure) = &assign.right[0]
        {
            closure.function.lock().parameters = parameters;
        }
        declaration
    }

    fn closure_of(proto: usize, shared: bool, upvalues: Vec<Upvalue>, body: Vec<Statement>) -> RValue {
        RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function {
                bytecode_proto_id: Some(proto),
                closure_constant: shared.then_some(0),
                body: Block(body),
                ..Function::default()
            }))),
            upvalues,
        })
    }

    #[test]
    fn a_copy_for_a_constant_with_another_shape_matches_its_specialization() {
        let (f, t, deep, out, v, out2) = (local("f"), local("t"), local("deep"), local("out"), local("v"), local("out2"));
        let body = vec![
            Statement::If(If::new(not_rv(local_value(&deep)), Block(vec![return_one(call1(global("clone"), local_value(&t)))]), Block::default())),
            assign_local(&out, call1(global("copyAll"), local_value(&t)), true),
            Statement::Assign(Assign::new(vec![LValue::Index(crate::Index::new(local_value(&out), string("deep")))], vec![boolean(true)])),
            return_one(local_value(&out)),
        ];
        let mut block = Block(vec![
            helper_with_params(&f, vec![t.clone(), deep.clone()], body),
            assign_local(&v, global("input"), true),
            assign_local(&out2, call1(global("copyAll"), local_value(&v)), true),
            Statement::Assign(Assign::new(vec![LValue::Index(crate::Index::new(local_value(&out2), string("deep")))], vec![boolean(true)])),
            Statement::Call(global_call("print", vec![local_value(&out2)])),
        ]);
        deinline(&mut block);
        let output = block.to_string();
        assert!(output.contains("print(f(input, true))"), "{output}");
    }

    #[test]
    fn a_copy_holding_both_specializations_in_its_arms_is_rebuilt_whole() {
        let (paint, b, on, button, n) = (local("paint"), local("b"), local("on"), local("button"), local("n"));
        let arm = |object: &RcLocal, auto: bool, alpha: f64| {
            vec![
                Statement::Assign(Assign::new(vec![LValue::Index(crate::Index::new(local_value(object), string("Auto")))], vec![boolean(auto)])),
                Statement::Assign(Assign::new(vec![LValue::Index(crate::Index::new(local_value(object), string("Alpha")))], vec![number(alpha)])),
            ]
        };
        let body = vec![Statement::If(If::new(local_value(&on), Block(arm(&b, true, 0.0)), Block(arm(&b, false, 0.5))))];
        let condition = bin(local_value(&n), BinaryOperation::GreaterThanOrEqual, number(50.0));
        let mut block = Block(vec![
            helper_with_params(&paint, vec![b.clone(), on.clone()], body),
            assign_local(&button, global("input"), true),
            assign_local(&n, global("count"), true),
            Statement::If(If::new(condition, Block(arm(&button, true, 0.0)), Block(arm(&button, false, 0.5)))),
        ]);
        deinline(&mut block);
        let output = block.to_string();
        assert!(output.contains("paint(button, n >= 50)") && !output.contains("paint(button, true)"), "{output}");
    }

    #[test]
    fn a_constant_is_never_inferred_for_a_parameter_a_literal_still_captures() {
        let (play, cb, m, act, child) = (local("play"), local("cb"), local("m"), local("act"), local("child"));
        let literal = |callback: &RcLocal, model: &RcLocal| {
            closure_of(7, false, vec![Upvalue::Copy(callback.clone()), Upvalue::Copy(model.clone())],
                vec![Statement::Call(Call::new(local_value(callback), vec![local_value(model)]))])
        };
        let body = vec![
            Statement::If(If::new(not_rv(local_value(&m)), Block(vec![void_return()]), Block::default())),
            Statement::Call(global_call("run", vec![literal(&cb, &m)])),
        ];
        let mut block = Block(vec![
            helper_with_params(&play, vec![cb.clone(), m.clone()], body),
            assign_local(&act, global("act"), true),
            assign_local(&child, global("input"), true),
            Statement::If(If::new(local_value(&child), Block(vec![Statement::Call(global_call("run", vec![literal(&act, &child)]))]), Block::default())),
        ]);
        deinline(&mut block);
        let output = block.to_string();
        assert!(!output.contains("play(act, true)"), "{output}");
    }

    #[test]
    fn a_shared_literal_only_ever_called_is_private() {
        let (binder, t, v) = (local("deepCopy"), local("t"), local("v"));
        let body = vec![Statement::Call(Call::new(local_value(&binder), vec![local_value(&v)]))];
        let declared = |escapes: bool| {
            let mut pattern = vec![
                assign_local(&binder, closure_of(3, true, vec![Upvalue::Ref(binder.clone())], body.clone()), true),
                return_one(RValue::Select(crate::Select::Call(Call::new(local_value(&binder), vec![local_value(&t)])))),
            ];
            if escapes {
                pattern.insert(1, Statement::Call(global_call("store", vec![local_value(&binder)])));
            }
            pattern
        };
        assert!(private_closures(&declared(false)).contains(&binder));
        assert!(!private_closures(&declared(true)).contains(&binder));
    }

    #[test]
    fn a_straight_tuple_declares_its_values_into_results() {
        let (unit, x) = (local("unit"), local("x"));
        let body = vec![
            assign_local(&unit, call1(global("norm"), local_value(&x)), true),
            Statement::Return(Return::new(vec![local_value(&unit), call1(global("scale"), local_value(&unit))])),
        ];
        assert!(straight_tuple_return(&body, std::slice::from_ref(&x)).is_some_and(|(lowered, results)| (lowered.len(), results.len()) == (2, 2)));
        let mut body = body;
        let Statement::Return(ret) = &mut body[1] else { unreachable!() };
        ret.values[1] = field(local_value(&unit), "k");
        let (lowered, results) = straight_tuple_return(&body, std::slice::from_ref(&x)).expect("one value each");
        assert_eq!(results[0], unit);
        assert_eq!(lowered.len(), 2);
        assert!(matches!(&lowered[1], Statement::Assign(a) if a.prefix && a.left[0].as_local() == Some(&results[1])));
        let other = local("other");
        let own = vec![
            assign_local(&unit, number(1.0), true),
            assign_local(&other, number(2.0), true),
            Statement::Return(Return::new(vec![local_value(&unit), local_value(&other)])),
        ];
        assert!(straight_tuple_return(&own, &[]).is_none());
    }

    #[test]
    fn the_same_leading_return_values_split_off_every_return() {
        let (p, c, a, b) = (local("p"), local("c"), local("a"), local("b"));
        let returning = |first: &RcLocal, last: &RcLocal| Statement::Return(Return::new(vec![local_value(first), local_value(last)]));
        let window = vec![
            Statement::If(If::new(local_value(&c), Block(vec![returning(&p, &a)]), Block::default())),
            returning(&p, &b),
        ];
        let (stripped, before) = returned_before(&window).expect("same leading value");
        assert!(matches!(before.as_slice(), [RValue::Local(l)] if *l == p));
        assert!(matches!(&stripped[1], Statement::Return(r) if r.values.len() == 1));
        let mixed = vec![
            Statement::If(If::new(local_value(&c), Block(vec![returning(&p, &a)]), Block::default())),
            returning(&b, &b),
        ];
        assert!(returned_before(&mixed).is_none());
        assert!(returned_before(&[return_one(local_value(&a))]).is_none());
    }

    #[test]
    fn an_orphan_goes_back_only_where_its_call_is_rebuilt() {
        let (scramble, v, key, x, k) = (local("scramble"), local("v"), local("key"), local("x"), local("k"));
        let body = |value: &RcLocal, flag: &RcLocal| {
            vec![
                Statement::If(If::new(local_value(flag), Block(vec![assign_local(value, Call::new(global("clamp"), vec![local_value(value), string("hi")]).into(), false)]), Block::default())),
                Statement::Call(global_call("log", vec![local_value(value)])),
            ]
        };
        let orphan = |used: bool| {
            let closure = Closure {
                node_origin: Default::default(),
                function: ByAddress(Arc::new(Mutex::new(Function {
                    bytecode_proto_id: Some(9),
                    parameters: vec![v.clone(), key.clone()],
                    body: Block(body(&v, &key)),
                    ..Function::default()
                }))),
                upvalues: Vec::new(),
            };
            let mut site = vec![assign_local(&x, global("input"), true), assign_local(&k, global("flag"), true)];
            if used {
                site.extend(body(&x, &k));
            } else {
                site.push(Statement::Call(global_call("log", vec![local_value(&x)])));
            }
            (Block(site), vec![(scramble.clone(), closure)])
        };
        let (mut block, mut aside) = orphan(true);
        deinline_with_orphans(&mut block, &mut aside);
        let output = block.to_string();
        assert!(aside.is_empty() && output.contains("scramble(x, flag)"), "{output}");
        let declared = block.0.iter().position(|s| matches!(s, Statement::Assign(a) if a.prefix && a.left[0].as_local() == Some(&scramble))).expect("declared again");
        let called = block.0.iter().position(|s| count_local_reads(std::slice::from_ref(s), &scramble) > 0).unwrap();
        assert_eq!(declared + 1, called);
        let (mut block, mut aside) = orphan(false);
        let before = block.to_string();
        deinline_with_orphans(&mut block, &mut aside);
        assert_eq!(block.to_string(), before);
        assert_eq!(aside.len(), 1);
    }

    #[test]
    fn a_helper_is_tried_only_where_line_info_shows_its_code() {
        let body = |value: &RcLocal, flag: &RcLocal| {
            vec![
                Statement::If(If::new(local_value(flag), Block(vec![assign_local(value, Call::new(global("clamp"), vec![local_value(value), string("hi")]).into(), false)]), Block::default())),
                Statement::Call(global_call("log", vec![local_value(value)])),
            ]
        };
        let function = |proto: Option<usize>, parameters: Vec<RcLocal>, body: Vec<Statement>| RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(Function { bytecode_proto_id: proto, parameters, body: Block(body), ..Function::default() }))),
            upvalues: Vec::new(),
        });
        let site = || {
            let (x, k) = (local("x"), local("k"));
            let mut site = vec![assign_local(&x, global("input"), true), assign_local(&k, global("flag"), true)];
            site.extend(body(&x, &k));
            site
        };
        let run = |present: Option<&[(u32, u32)]>, inner: Option<usize>| {
            let (scramble, v, key) = (local("scramble"), local("v"), local("key"));
            let helper = function(Some(9), vec![v.clone(), key.clone()], body(&v, &key));
            let mut block = vec![assign_local(&scramble, helper, true)];
            block.extend(site());
            block.push(Statement::Call(global_call("other", vec![function(inner, Vec::new(), site())])));
            let mut block = Block(block);
            let _evidence = evidence::enter(present.map(|present| {
                let mut copies = evidence::Copies::new(0);
                copies.present.extend(present.iter().copied());
                copies.copies.extend(present.iter().map(|&pair| (pair, 1)));
                copies
            }));
            let before = block.to_string();
            deinline(&mut block);
            let output = block.to_string();
            (output.matches("scramble(").count() - 1, output == before)
        };
        assert_eq!(run(None, Some(4)), (2, false));
        assert_eq!(run(Some(&[(0, 9), (4, 9)]), Some(4)), (2, false));
        assert_eq!(run(Some(&[(4, 9)]), Some(4)), (1, false));
        assert_eq!(run(Some(&[(0, 9)]), Some(4)), (1, false));
        assert_eq!(run(Some(&[]), Some(4)), (0, true));
        assert_eq!(run(Some(&[(4, 3)]), Some(4)), (0, true));
        assert_eq!(run(Some(&[]), None), (1, false));
    }

    #[test]
    fn a_nil_leaf_stands_for_an_empty_arm_of_a_result_declared_without_a_value() {
        let (f, c, x, r) = (local("f"), local("c"), local("x"), local("r"));
        let body = vec![
            Statement::If(If::new(not_rv(local_value(&c)), Block(vec![return_one(RValue::Literal(Literal::Nil))]), Block::default())),
            return_one(Call::new(global("wrap"), vec![local_value(&c), string("x")]).into()),
        ];
        let site = |arm: Vec<Statement>| {
            let mut block = Block(vec![
                helper_with_params(&f, vec![c.clone()], body.clone()),
                assign_local(&x, global("input"), true),
                init_less_decl(&r),
                Statement::If(If::new(
                    local_value(&x),
                    Block(vec![assign_local(&r, Call::new(global("wrap"), vec![local_value(&x), string("x")]).into(), false)]),
                    Block(arm),
                )),
                Statement::Call(global_call("print", vec![local_value(&r)])),
            ]);
            deinline(&mut block);
            block.to_string()
        };
        let output = site(Vec::new());
        assert!(output.contains("local r = f(input)"), "{output}");
        let output = site(vec![assign_local(&r, number(1.0), false)]);
        assert!(!output.contains("f(input)"), "{output}");
    }

    #[test]
    fn a_helper_local_returned_on_some_paths_is_the_result_itself() {
        let (f, p, v, x, r) = (local("f"), local("p"), local("v"), local("x"), local("r"));
        let lookup = |of: &RcLocal| RValue::Call(Call::new(global("lookup"), vec![local_value(of), string("a")]));
        let fallback = |of: &RcLocal| RValue::Call(Call::new(global("fallback"), vec![local_value(of), string("b")]));
        let keep = |of: &RcLocal| Statement::Call(global_call("keep", vec![closure_of(5, false, vec![Upvalue::Ref(of.clone())], Vec::new())]));
        let run = |captured: bool| {
            let mut body = vec![
                assign_local(&v, lookup(&p), true),
                Statement::If(If::new(local_value(&v), Block(vec![return_one(local_value(&v))]), Block::default())),
                return_one(fallback(&p)),
            ];
            let mut site = vec![
                assign_local(&x, global("input"), true),
                assign_local(&r, lookup(&x), true),
                Statement::If(If::new(not_rv(local_value(&r)), Block(vec![assign_local(&r, fallback(&x), false)]), Block::default())),
                Statement::Call(global_call("print", vec![local_value(&r)])),
            ];
            if captured {
                body.insert(1, keep(&v));
                site.insert(2, keep(&r));
            }
            site.insert(0, helper_with_params(&f, vec![p.clone()], body));
            let mut block = Block(site);
            deinline(&mut block);
            block.to_string()
        };
        let output = run(false);
        assert!(output.contains("f(input)"), "{output}");
        let output = run(true);
        assert!(!output.contains("f(input)"), "{output}");
    }

    #[test]
    fn a_call_the_helper_truncates_matches_a_site_call_taking_one_value() {
        let (helper, s, x) = (local("first"), local("s"), local("x"));
        let produce = |of: &RcLocal| Call::new(global("produce"), vec![field(local_value(of), "name"), string("!")]);
        let run = |arguments: Vec<RValue>| {
            let mut block = Block(vec![
                assign_local(&x, global("input"), true),
                helper_with(&helper, std::slice::from_ref(&s), vec![return_one(RValue::Select(crate::Select::Call(produce(&s))))]),
                Statement::Call(global_call("print", arguments)),
            ]);
            deinline(&mut block);
            block.to_string()
        };
        let output = run(vec![RValue::Call(produce(&x)), number(1.0)]);
        assert!(output.contains("print(first(x), 1)"), "{output}");
        let output = run(vec![number(1.0), RValue::Call(produce(&x))]);
        assert!(output.contains("print(1, produce(x.name, \"!\"))"), "{output}");
    }

    fn probe(copies: &[(u32, u32, u32)], nested: &[(u32, u32, u32)]) -> Progress {
        let mut census = evidence::Copies::new(0);
        for &(caller, helper, count) in copies {
            census.copies.insert((caller, helper), count);
        }
        census.nested.extend(nested.iter().copied());
        let lines = Evidence::new(std::rc::Rc::new(census));
        for proto in 1..8usize {
            lines.protos.borrow_mut().insert(proto as FnPtr, Some(proto));
        }
        Progress { lines: Some(std::rc::Rc::new(lines)), ..Progress::default() }
    }

    #[test]
    fn helpers_below_the_floor_are_rebuilt_in_a_function_only_where_matches_are_its_copies() {
        let (f, g, h) = (local("f"), local("g"), local("h"));
        let mut progress = probe(&[(1, 10, 3), (2, 10, 2), (3, 11, 2), (0, 12, 1)], &[]);
        progress.probed.insert((Some(1 as FnPtr), f.clone()), (3, Some(10), false));
        progress.probed.insert((Some(2 as FnPtr), f.clone()), (3, Some(10), false));
        progress.probed.insert((Some(3 as FnPtr), g.clone()), (1, Some(11), false));
        progress.rebuilt.insert((Some(3 as FnPtr), g.clone()), 1);
        progress.probed.insert((None, h.clone()), (1, Some(12), false));
        let admitted = admitted_pairs(&progress);
        assert!(admitted.contains(&(Some(1 as FnPtr), f.clone())));
        assert!(!admitted.contains(&(Some(2 as FnPtr), f)));
        assert!(admitted.contains(&(Some(3 as FnPtr), g)));
        assert!(admitted.contains(&(None, h)));
    }

    #[test]
    fn a_helper_whose_copies_sit_inside_another_admitted_one_waits_for_it() {
        let (outer, inner) = (local("outer"), local("inner"));
        let mut progress = probe(&[(1, 10, 1), (1, 11, 1)], &[(1, 10, 11)]);
        progress.probed.insert((Some(1 as FnPtr), outer.clone()), (1, Some(10), false));
        progress.probed.insert((Some(1 as FnPtr), inner.clone()), (1, Some(11), false));
        let admitted = admitted_pairs(&progress);
        assert!(admitted.contains(&(Some(1 as FnPtr), outer)));
        assert!(!admitted.contains(&(Some(1 as FnPtr), inner)));
    }

    #[test]
    fn rebuilt_calls_of_a_helper_are_counted_in_a_block_but_not_in_function_bodies() {
        let (f, x) = (local("f"), local("x"));
        let rebuilt = || Call::new(RValue::Local(f.clone()), vec![RValue::Local(x.clone())]).reconstructed(crate::call_origins::Kind::StatementDeinline);
        let raw = Call::new(RValue::Local(f.clone()), vec![]);
        let body = Function { body: Block(vec![Statement::Call(rebuilt())]), ..Function::default() };
        let closure = RValue::Closure(Closure {
            node_origin: Default::default(),
            function: ByAddress(Arc::new(Mutex::new(body))),
            upvalues: vec![],
        });
        let stmts = vec![
            Statement::Call(rebuilt()),
            assign_local(&x, RValue::Call(rebuilt()), true),
            Statement::Call(raw),
            assign_local(&x, closure, false),
        ];
        let mut out = FxHashMap::default();
        count_rebuilt_calls(&stmts, &FxHashSet::from_iter([f.clone()]), None, &mut out);
        assert_eq!(out.get(&(None, f.clone())), Some(&2));
        assert!(wrapped_callee(&stmts[..1]) == Some(&f));
        assert!(holds_rebuilt_call(&stmts[2..3], &f) == false && holds_rebuilt_call(&stmts[..1], &f));
    }

    #[test]
    fn an_upvalue_capture_matches_a_copy_of_a_local_never_reassigned() {
        let (once, rebound) = (local("once"), local("rebound"));
        let census = |reassigned: bool| {
            let mut block = vec![assign_local(&once, number(1.0), true), assign_local(&rebound, number(1.0), true)];
            if reassigned {
                block.push(assign_local(&rebound, number(2.0), false));
            }
            crate::deinline_safety::CaptureSafety::new(&Block(block))
        };
        let function = ByAddress(Arc::new(Mutex::new(Function { bytecode_proto_id: Some(3), ..Function::default() })));
        let closure = |upvalue: Upvalue| Closure { node_origin: Default::default(), function: function.clone(), upvalues: vec![upvalue] };
        let (params, locals) = (FxHashSet::default(), FxHashSet::default());
        let unify = |captures: &crate::deinline_safety::CaptureSafety, pattern: Upvalue, site: Upvalue| {
            let ctx = MatchCtx { params: &params, locals: &locals, captures: Some(captures), fold: None, statement: true };
            unify_closure(&ctx, &closure(pattern), &closure(site), false, &mut Bindings::default()).is_ok()
        };
        assert!(unify(&census(false), Upvalue::Ref(once.clone()), Upvalue::Copy(once.clone())));
        assert!(unify(&census(true), Upvalue::Ref(rebound.clone()), Upvalue::Ref(rebound.clone())));
        assert!(!unify(&census(true), Upvalue::Ref(rebound.clone()), Upvalue::Copy(rebound.clone())));
        assert!(!unify(&census(false), Upvalue::Copy(once.clone()), Upvalue::Ref(once.clone())));
        assert!(!unify(&census(false), Upvalue::Ref(once.clone()), Upvalue::Copy(rebound.clone())));
    }
}
