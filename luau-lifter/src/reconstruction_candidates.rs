//! Preserve prospective scalar helper binders before parallel child lifting.
//! The later AST matcher independently proves every accepted reconstruction.
use crate::{deserializer::{constant::Constant, function::Function}, instruction::Instruction, op_code::OpCode};
use rustc_hash::FxHashMap;

const LINE_LIMIT: usize = 4 * 1024 * 1024;

const SPAN_LIMIT: usize = 8 * 1024 * 1024;

pub(crate) fn retain(function: &Function, name: Option<&str>) -> bool {
    name.is_some_and(|name| name.len() <= 256 && ast::valid_source_name(name))
        && !function.is_vararg
        && function.num_upvalues == 0
        && function.num_parameters >= 1
        && scalar_body(&function.instructions)
}

/// For each prototype, whether line info shows its code inside another
/// prototype: Luau `-O2` inlined it there. A prototype's lines run from its
/// `linedefined` to the last line its own code has; a line belongs to the
/// innermost such span. A PC of one prototype on a line of another one's
/// span is that other one's code. On the first or last line of the span,
/// which the definer's own code may share (`t.f = function() ... end, g =
/// 1`, `task.spawn(function() ... end)`), it counts only as an operation the
/// function has itself, never as the creation, a move or a store of a
/// value, nor within an enclosing function's run of PCs on that line that
/// creates a closure. This only lets the SSA inliner keep a function's
/// binder for
/// the de-inliner ([`ast::Function::inlined_by_compiler`]); the de-inliner
/// still proves every call it rebuilds. Without line info nothing is.
/// O(lines spanned + PCs).
/// Also which lines are such a function's.
pub(crate) fn inlined_prototypes(functions: &[Function], lines: &[Vec<Option<u32>>]) -> (Vec<bool>, Vec<bool>) {
    let mut inlined = vec![false; functions.len()];
    let mut spans: Vec<Option<(u32, u32)>> = functions
        .iter()
        .zip(lines)
        .map(|(function, lines)| {
            let start = u32::try_from(function.line_defined).ok().filter(|&line| line != 0)?;
            let end = lines.iter().flatten().copied().max()?.max(start);
            Some((start, end))
        })
        .collect();
    enclose_children(functions, &mut spans);
    let Some(last) = spans.iter().flatten().map(|&(_, end)| end).max() else { return (inlined, Vec::new()) };
    if last as usize > LINE_LIMIT {
        return (inlined, Vec::new());
    }
    let opcode_of = |instruction: &Instruction| match instruction {
        Instruction::BC { op_code, .. } | Instruction::AD { op_code, .. } | Instruction::E { op_code, .. } => *op_code,
    };
    let shared = |opcode: OpCode| {
        matches!(
            opcode,
            OpCode::LOP_NEWCLOSURE | OpCode::LOP_DUPCLOSURE | OpCode::LOP_CAPTURE | OpCode::LOP_MOVE | OpCode::LOP_NOP
                | OpCode::LOP_SETTABLEKS | OpCode::LOP_SETTABLE | OpCode::LOP_SETTABLEN | OpCode::LOP_SETGLOBAL
                | OpCode::LOP_SETUPVAL | OpCode::LOP_RETURN | OpCode::LOP_PREPVARARGS | OpCode::LOP_COVERAGE
        )
    };
    let mut own: Vec<Option<[u64; 4]>> = vec![None; functions.len()];
    let mut owner = vec![u32::MAX; last as usize + 1];
    let mut order: Vec<usize> = (0..functions.len()).filter(|&p| spans[p].is_some()).collect();
    order.sort_by_key(|&p| {
        let (start, end) = spans[p].unwrap();
        (std::cmp::Reverse(end - start), p)
    });
    for &p in &order {
        let (start, end) = spans[p].unwrap();
        owner[start as usize..=end as usize].fill(p as u32);
    }
    for (caller, lines) in lines.iter().enumerate() {
        let instructions = &functions[caller].instructions;
        let mut creating: Option<Vec<bool>> = None;
        let mut creating_at = |pc: usize| {
            creating.get_or_insert_with(|| {
                let mut creating = vec![false; lines.len()];
                let mut run = 0;
                while run < lines.len() {
                    let mut next = run + 1;
                    while next < lines.len() && lines[next] == lines[run] {
                        next += 1;
                    }
                    let creates = instructions.get(run..next).is_some_and(|run| {
                        run.iter().any(|instruction| matches!(opcode_of(instruction), OpCode::LOP_NEWCLOSURE | OpCode::LOP_DUPCLOSURE))
                    });
                    creating[run..next].fill(creates);
                    run = next;
                }
                creating
            })[pc]
        };
        for (pc, line) in lines.iter().enumerate() {
            let Some(line) = *line else { continue };
            let Some(&helper) = owner.get(line as usize) else { continue };
            if helper == u32::MAX || helper as usize == caller || inlined[helper as usize] {
                continue;
            }
            let helper = helper as usize;
            let Some((start, end)) = spans[helper] else { continue };
            let own_code = (start < line && line < end) || {
                let Some(opcode) = instructions.get(pc).map(opcode_of) else { continue };
                let bit = opcode as usize & 255;
                let bits = own[helper].get_or_insert_with(|| {
                    let mut bits = [0u64; 4];
                    for instruction in &functions[helper].instructions {
                        let opcode = opcode_of(instruction) as usize & 255;
                        bits[opcode / 64] |= 1 << (opcode % 64);
                    }
                    bits
                });
                let encloses = spans[caller].is_some_and(|(outer_start, outer_end)| outer_start <= start && end <= outer_end);
                !shared(opcode) && bits[bit / 64] & (1 << (bit % 64)) != 0 && !(encloses && creating_at(pc))
            };
            if own_code {
                if ast::env_flag!("MEDAL_TRACE_INLINED") {
                    eprintln!("INLINED helper=p{helper} start={start} end={end} caller=p{caller} pc={pc} line={line}");
                }
                inlined[helper] = true;
            }
        }
    }
    let lines = owner.iter().map(|&owner| inlined.get(owner as usize).copied().unwrap_or(false)).collect();
    (inlined, lines)
}

fn enclose_children(functions: &[Function], spans: &mut [Option<(u32, u32)>]) {
    fn end_of(function: usize, functions: &[Function], spans: &mut [Option<(u32, u32)>], depth: usize) -> Option<u32> {
        let mut end = spans[function]?.1;
        if depth < 64 {
            for &child in &functions[function].functions {
                if child != function && let Some(child_end) = end_of(child, functions, spans, depth + 1) {
                    end = end.max(child_end);
                }
            }
        }
        if let Some((_, own)) = &mut spans[function] {
            *own = end;
        }
        Some(end)
    }
    for function in 0..functions.len() {
        end_of(function, functions, spans, 0);
    }
}

/// The inlined copies line info shows (plan E1, [`ast::deinline::evidence`]):
/// for each caller prototype, how many copies of each helper prototype its
/// code holds. A helper is every prototype with line info but the main one;
/// its span runs from its `linedefined` to the last line its code has.
///
/// Each PC of a caller is the innermost helper span holding its line, but
/// never the caller's own or one around it (the caller's own code), nor the
/// helper whose definition the caller writes on that helper's first line
/// (the closure creation, its captures and the store or move of it). A copy
/// starts at such a PC and goes on while the lines are lines the helper's
/// code has (a helper inlined inside it continues it), until a copy that
/// reached the helper's last line starts again at its first line (two copies
/// back to back). A helper whose code has one line only restarts where the
/// first operation of its own code comes again after the copy went past it
/// (two copies back to back again). Copies that
/// merge undercount, and split ones overcount, which only refuses matches.
/// `None` without line info. O(lines spanned + PCs · nesting depth).
pub(crate) fn inlined_copies(functions: &[Function], lines: &[Vec<Option<u32>>], main: usize) -> Option<ast::deinline::evidence::Copies> {
    use OpCode::*;
    let opcode_of = |instruction: &Instruction| match instruction {
        Instruction::BC { op_code, .. } | Instruction::AD { op_code, .. } | Instruction::E { op_code, .. } => *op_code,
    };
    struct Helper {
        span: (u32, u32),
        lines: LineSet,
        first: u32,
        last: u32,
        single: Option<Vec<u8>>,
        edge_kinds: [(u32, Vec<u8>); 2],
    }
    const LOAD: u8 = 10;
    let kind = |opcode: OpCode| -> Option<u8> {
        Some(match opcode {
            LOP_ADD | LOP_ADDK => 1,
            LOP_SUB | LOP_SUBK | LOP_SUBRK => 2,
            LOP_MUL | LOP_MULK => 3,
            LOP_DIV | LOP_DIVK | LOP_DIVRK => 4,
            LOP_MOD | LOP_MODK => 5,
            LOP_POW | LOP_POWK => 6,
            LOP_IDIV | LOP_IDIVK => 7,
            LOP_AND | LOP_ANDK => 8,
            LOP_OR | LOP_ORK => 9,
            LOP_LOADNIL | LOP_LOADB | LOP_LOADN | LOP_LOADK | LOP_LOADKX => LOAD,
            LOP_JUMPIFEQ | LOP_JUMPIFNOTEQ | LOP_JUMPIFLE | LOP_JUMPIFNOTLE | LOP_JUMPIFLT | LOP_JUMPIFNOTLT | LOP_JUMPXEQKNIL
            | LOP_JUMPXEQKB | LOP_JUMPXEQKN | LOP_JUMPXEQKS => 11,
            LOP_JUMPIF | LOP_JUMPIFNOT => 12,
            LOP_GETTABLE | LOP_GETTABLEKS | LOP_GETTABLEN => 13,
            LOP_SETTABLE | LOP_SETTABLEKS | LOP_SETTABLEN => 14,
            LOP_CALL | LOP_CALLFB => 15,
            LOP_MOVE | LOP_JUMP | LOP_JUMPBACK | LOP_JUMPX | LOP_NOP | LOP_COVERAGE | LOP_RETURN | LOP_FASTCALL
            | LOP_FASTCALL1 | LOP_FASTCALL2 | LOP_FASTCALL2K | LOP_FASTCALL3 => return None,
            other => 16 + (other as u8 & 127),
        })
    };
    let mut code_lines = 0usize;
    let ranges: Vec<Option<(u32, u32)>> = lines.iter().map(|pcs| line_range(pcs)).collect();
    for (id, (function, range)) in functions.iter().zip(&ranges).enumerate() {
        let &Some((min, max)) = range else { continue };
        if max as usize > LINE_LIMIT || function.line_defined > LINE_LIMIT {
            return None;
        }
        if id != main {
            code_lines += (max - min) as usize + 1;
            if code_lines > SPAN_LIMIT {
                return None;
            }
        }
    }
    let mut helpers: Vec<Option<Helper>> = Vec::with_capacity(functions.len());
    for (id, (function, pcs)) in functions.iter().zip(lines).enumerate() {
        if id == main {
            helpers.push(None);
            continue;
        }
        let Some(range) = ranges[id] else {
            helpers.push(None);
            continue;
        };
        let own = LineSet::new(pcs, range);
        let start = u32::try_from(function.line_defined).ok()?;
        let own_end = range.1.max(start);
        let first = pcs.iter().flatten().copied().filter(|&line| line >= start).min().unwrap_or(start);
        let last = function
            .instructions
            .iter()
            .zip(pcs)
            .rev()
            .filter(|(instruction, _)| opcode_of(instruction) != LOP_RETURN)
            .find_map(|(_, line)| line.filter(|&line| line >= first))
            .unwrap_or(own_end);
        let end = function
            .instructions
            .iter()
            .zip(pcs)
            .filter(|(instruction, _)| opcode_of(instruction) != LOP_RETURN)
            .filter_map(|(_, line)| line.filter(|&line| line >= first))
            .max()
            .unwrap_or(last)
            .max(first);
        let mut edge_kinds = [(first, Vec::new()), (end, Vec::new())];
        let mut pc = 0;
        while let Some(instruction) = function.instructions.get(pc) {
            let opcode = opcode_of(instruction);
            if let Some(line) = pcs.get(pc).copied().flatten().filter(|&line| line == first || line == end)
                && let Some(kind) = kind(opcode)
            {
                for (edge, kinds) in &mut edge_kinds {
                    if *edge == line { kinds.push(kind); }
                }
            }
            pc += if opcode.has_aux() { 2 } else { 1 };
        }
        let single = (first == end).then(|| edge_kinds[0].1.clone());
        helpers.push(Some(Helper { span: (start, end), lines: own, first, last, single, edge_kinds }));
    }
    let folds: Vec<bool> = functions
        .iter()
        .zip(&helpers)
        .map(|(function, helper)| helper.as_ref().is_some_and(|helper| helper.single.is_some()) && folding_helper(function))
        .collect();
    let last = helpers.iter().flatten().map(|helper| helper.span.1).max()?;
    let spanned: usize = helpers.iter().flatten().map(|helper| (helper.span.1 - helper.span.0) as usize + 1).sum();
    if spanned > SPAN_LIMIT {
        return None;
    }
    let mut starts = vec![0u32; last as usize + 2];
    for helper in helpers.iter().flatten() {
        let (start, end) = helper.span;
        for line in start..=end {
            starts[line as usize + 1] += 1;
        }
    }
    for line in 1..starts.len() {
        starts[line] += starts[line - 1];
    }
    let mut owners = vec![0u32; spanned];
    let mut filled = starts.clone();
    for (id, helper) in helpers.iter().enumerate() {
        let Some(helper) = helper else { continue };
        let (start, end) = helper.span;
        for line in start..=end {
            owners[filled[line as usize] as usize] = id as u32;
            filled[line as usize] += 1;
        }
    }
    let spans: Vec<(u32, u32)> = helpers.iter().map(|helper| helper.as_ref().map_or((u32::MAX, 0), |helper| helper.span)).collect();
    let width = |id: u32| {
        let (start, end) = spans[id as usize];
        end - start
    };
    for line in 0..=last as usize {
        owners[starts[line] as usize..starts[line + 1] as usize].sort_unstable_by_key(|&id| (width(id), id));
    }
    let helper_at = |line: u32| -> &[u32] {
        match starts.get(line as usize..line as usize + 2) {
            Some(&[from, to]) => &owners[from as usize..to as usize],
            _ => &[],
        }
    };
    let definition = |opcode: OpCode| {
        matches!(opcode, LOP_NEWCLOSURE | LOP_DUPCLOSURE | LOP_CAPTURE | LOP_PREPVARARGS | LOP_SETTABLEKS | LOP_SETGLOBAL | LOP_SETUPVAL | LOP_MOVE)
    };
    let mut copies = ast::deinline::evidence::Copies::new(main);
    let mut folded_callers: Vec<usize> = Vec::new();
    for (caller, pcs) in lines.iter().enumerate() {
        if pcs.is_empty() {
            continue;
        }
        let caller_id = caller as u32;
        let own = helpers[caller].as_ref().map(|helper| helper.span);
        let mut previous = None;
        let holds_copies = pcs.iter().any(|&line| {
            let line = match line {
                Some(line) if previous != Some(line) => line,
                _ => return false,
            };
            previous = Some(line);
            let owners = helper_at(line);
            !(owners.first() == Some(&caller_id) && own.is_some_and(|(start, end)| start < line && line < end))
                && owners.iter().any(|&id| {
                    let (start, end) = spans[id as usize];
                    id != caller_id
                        && !own.is_some_and(|(own_start, own_end)| start <= own_start && own_end <= end)
                        && helpers[id as usize].as_ref().is_some_and(|helper| helper.lines.contains(line))
                })
        });
        if !holds_copies {
            continue;
        }
        let instructions = &functions[caller].instructions;
        let constants = &functions[caller].constants;
        let mut folded_any = false;
        let mut copied_any = false;
        let mut copy_refs = |copies: &mut ast::deinline::evidence::Copies, outer: u32, inner: Option<u32>, pc: usize| {
            let Some(instruction) = instructions.get(pc) else { return };
            instruction_numbers(instruction, constants, &mut |value| {
                for helper in std::iter::once(outer).chain(inner.filter(|&inner| inner != outer)) {
                    *copies.copy_refs.entry((caller_id, helper, value.to_bits())).or_default() += 1;
                }
                copied_any = true;
            });
        };
        let mut fold_copy = |copies: &mut ast::deinline::evidence::Copies, owner: u32, around: u32, pc: usize| -> bool {
            if !folds[owner as usize] {
                return false;
            }
            let Some(value) = instructions.get(pc).and_then(|instruction| loaded_number(instruction, constants)) else { return false };
            let entry = copies.constant_copies.entry((caller_id, owner, value.to_bits())).or_default();
            if owner == around {
                entry.outermost += 1;
            } else {
                entry.nested += 1;
            }
            folded_any = true;
            true
        };
        #[derive(Clone, Copy, PartialEq)]
        enum Run {
            Plain,
            Defining,
            After,
        }
        let creating: std::cell::OnceCell<(Vec<Run>, Vec<usize>, FxHashMap<usize, Vec<usize>>)> = std::cell::OnceCell::new();
        let runs = || {
            creating.get_or_init(|| {
                let mut creating = vec![Run::Plain; pcs.len()];
                let mut run_of = vec![0usize; pcs.len()];
                let mut made_in: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
                let mut run = 0;
                while run < pcs.len() {
                    let mut next = run + 1;
                    while next < pcs.len() && pcs[next] == pcs[run] {
                        next += 1;
                    }
                    run_of[run..next].fill(run);
                    for pc in run..next {
                        let made = match instructions.get(pc) {
                            Some(Instruction::AD { op_code: LOP_NEWCLOSURE, d, .. }) => functions[caller].functions.get(*d as usize).copied(),
                            Some(Instruction::AD { op_code: LOP_DUPCLOSURE, d, .. }) => match constants.get(*d as usize) {
                                Some(Constant::Closure(child)) => Some(*child),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(made) = made {
                            made_in.entry(run).or_default().push(made);
                        }
                    }
                    let closure = (run..next).rev().find_map(|pc| match instructions.get(pc)? {
                        Instruction::AD { op_code: LOP_NEWCLOSURE | LOP_DUPCLOSURE, a, .. }
                        | Instruction::BC { op_code: LOP_NEWCLOSURE | LOP_DUPCLOSURE, a, .. } => Some((pc, *a)),
                        _ => None,
                    });
                    if let Some((at, register)) = closure {
                        let mut end = at + 1;
                        while end < next && instructions.get(end).is_some_and(|instruction| opcode_of(instruction) == LOP_CAPTURE) {
                            end += 1;
                        }
                        let takes = |instruction: &Instruction| match *instruction {
                            Instruction::BC { op_code: LOP_SETTABLEKS | LOP_SETTABLE | LOP_SETTABLEN | LOP_SETGLOBAL | LOP_SETUPVAL, a, .. } => a == register,
                            Instruction::BC { op_code: LOP_MOVE, b, .. } => b == register,
                            Instruction::BC { op_code: LOP_CALL, a, b, .. } => a < register && (b == 0 || register < a.saturating_add(b)),
                            _ => false,
                        };
                        let taken = (end..next).any(|pc| instructions.get(pc).is_some_and(|instruction| takes(instruction)));
                        let end = if taken { next } else { end.min(next) };
                        creating[run..end].fill(Run::Defining);
                        creating[end..next].fill(Run::After);
                    }
                    run = next;
                }
                (creating, run_of, made_in)
            })
        };
        let creating_at = |pc: usize| runs().0[pc];
        let creates = |pc: usize, helper: u32| {
            let (_, run_of, made_in) = runs();
            run_of.get(pc).and_then(|run| made_in.get(run)).is_some_and(|made| made.contains(&(helper as usize)))
        };
        let made_at = |pc: usize| match instructions.get(pc) {
            Some(Instruction::AD { op_code: LOP_NEWCLOSURE, d, .. }) => functions[caller].functions.get(*d as usize).copied(),
            Some(Instruction::AD { op_code: LOP_DUPCLOSURE, d, .. }) => match constants.get(*d as usize) {
                Some(Constant::Closure(child)) => Some(*child),
                _ => None,
            },
            _ => None,
        };
        let last_code_line = pcs.iter().flatten().copied().max();
        let innermost = |line: u32, opcode: OpCode, pc: usize| {
            let owners = helper_at(line);
            if opcode == LOP_RETURN
                && pc + 1 == instructions.len()
                && last_code_line == Some(line)
                && owners.iter().all(|&id| {
                    let (start, end) = spans[id as usize];
                    id == caller_id || start == line || own.is_some_and(|(own_start, own_end)| start <= own_start && own_end <= end)
                })
            {
                return None;
            }
            if owners.first() == Some(&caller_id) && own.is_some_and(|(own_start, own_end)| own_start < line && line < own_end) {
                return None;
            }
            let made = made_at(pc);
            owners.iter().copied().find(|&id| {
                let (start, end) = spans[id as usize];
                let defines = line == start && (own.is_none_or(|(own_start, _)| own_start <= start) || creates(pc, id));
                let edge = helpers[id as usize].as_ref().and_then(|helper| {
                    helper.edge_kinds.iter().find(|(edge, _)| *edge == line).map(|(_, kinds)| kinds)
                });
                let shared_line_op = edge.is_none_or(|kinds| {
                    kind(opcode).map_or(kinds.is_empty(), |kind| kinds.contains(&kind))
                        || ((folds[id as usize] || kinds.iter().any(|kind| (1..=9).contains(kind)))
                            && instructions.get(pc).and_then(|instruction| loaded_number(instruction, constants)).is_some())
                });
                let after_definition = defines && creating_at(pc) == Run::After;
                let strict_op = !after_definition
                    || edge.is_some_and(|kinds| kind(opcode).is_some_and(|kind| kinds.contains(&kind)));
                let code_line = helpers[id as usize].as_ref().is_some_and(|helper| helper.lines.contains(line));
                id != caller_id
                    && made != Some(id as usize)
                    && code_line
                    && shared_line_op
                    && strict_op
                    && !own.is_some_and(|(own_start, own_end)| start <= own_start && own_end <= end)
                    && !(defines
                        && match creating_at(pc) {
                            Run::Defining => true,
                            Run::After => false,
                            Run::Plain => definition(opcode),
                        })
            })
        };
        let mut last_line: Option<(u32, Option<u32>)> = None;
        let mut current: Option<(u32, u32, usize, usize, bool)> = None;
        let mut nested: Vec<(u32, u32, usize, usize, bool)> = Vec::new();
        let mut complete = false;
        let mut made_recently: Vec<u32> = Vec::new();
        let mut copy_literals: Vec<u32> = Vec::new();
        let ends_statement = |instruction: &Instruction| {
            matches!(instruction,
                Instruction::BC { op_code: LOP_SETTABLEKS | LOP_SETTABLE | LOP_SETTABLEN | LOP_SETGLOBAL | LOP_SETUPVAL | LOP_RETURN, .. }
                    | Instruction::BC { op_code: LOP_CALL, c: 1, .. }
                    | Instruction::AD { op_code: LOP_JUMP | LOP_JUMPBACK, .. }
                    | Instruction::E { op_code: LOP_JUMPX, .. })
        };
        let advance = |single: &[u8], passed: usize, began: usize, pc: usize| -> Option<usize> {
            let Some(here) = instructions.get(pc).and_then(|instruction| kind(opcode_of(instruction))) else { return Some(passed) };
            let passed = passed.min(single.len());
            let began = began.min(passed.saturating_sub(1));
            let first = single.get(began).copied();
            match single[passed..].iter().position(|&own| own == here) {
                Some(at) => Some(passed + at + 1),
                None if passed > 0 && first == Some(here) && reads_previous_result(instructions, pc) => Some(passed),
                None if passed > 0 && single.len() - began == 1 && first == Some(here) => None,
                None if passed > 0 && single.len() - began >= 2 && first == Some(here) => {
                    let mut next = pc + if opcode_of(&instructions[pc]).has_aux() { 2 } else { 1 };
                    let second = loop {
                        let Some(instruction) = instructions.get(next) else { break None };
                        if pcs.get(next).copied().flatten() != pcs[pc] {
                            break None;
                        }
                        let opcode = opcode_of(instruction);
                        if let Some(kind) = kind(opcode).filter(|&kind| kind != LOAD || single[began + 1..].contains(&LOAD)) {
                            break Some(kind);
                        }
                        next += if opcode.has_aux() { 2 } else { 1 };
                    };
                    if second.is_some_and(|second| single[began + 1..].contains(&second)) { None } else { Some(passed) }
                }
                None => Some(passed),
            }
        };
        let goes_on = |(helper, reached, passed, began, returned): &mut (u32, u32, usize, usize, bool), line: u32, pc: usize, complete: bool| {
            let copy = helpers[*helper as usize].as_ref().unwrap();
            if !copy.lines.contains(line) {
                return false;
            }
            let (start, end) = copy.span;
            let inside = start <= line && line <= end;
            if *returned && !inside {
                return false;
            }
            let opening = copy.edge_kinds[0].1.first().copied();
            let again = line == copy.first
                && *reached > copy.first
                && opening.is_some()
                && instructions.get(pc).and_then(|instruction| kind(opcode_of(instruction))) == opening;
            let mut restarts = inside && ((*reached == copy.last && line < copy.last) || again);
            if let Some(single) = &copy.single
                && line == copy.first
            {
                match advance(single, *passed, *began, pc) {
                    Some(_) if complete && instructions.get(pc).is_some_and(|instruction| kind(opcode_of(instruction)).is_some()) => {
                        restarts = true
                    }
                    Some(next) => {
                        if *passed == 0 && next > 0 {
                            *began = next - 1;
                        }
                        *passed = next;
                    }
                    None => restarts = true,
                }
            }
            if !restarts && inside {
                *returned |= line == copy.last && *reached > copy.last;
                *reached = line;
            }
            !restarts
        };
        let start_copy = |helper: u32, line: u32, pc: usize| {
            let copy = helpers[helper as usize].as_ref().unwrap();
            let passed = match &copy.single {
                Some(single) if line == copy.first => advance(single, 0, 0, pc).unwrap_or(0),
                _ => 0,
            };
            (helper, line, passed, passed.saturating_sub(1), false)
        };
        let enclosing = |helper: u32, pc: usize| {
            let mut outer = helper;
            let mut seen: Vec<u32> = Vec::new();
            let mut at = pc;
            let mut inner = pcs.get(pc).copied().flatten().map(|line| start_copy(helper, line, pc));
            while let (Some(instruction), Some(Some(line))) = (instructions.get(at), pcs.get(at).copied()) {
                let opcode = opcode_of(instruction);
                if at > pc
                    && outer == helper
                    && helpers[helper as usize].as_ref().unwrap().lines.contains(line)
                    && let Some(state) = &mut inner
                    && !goes_on(state, line, at, false)
                {
                    break;
                }
                if !helpers[outer as usize].as_ref().unwrap().lines.contains(line) {
                    match innermost(line, opcode, at) {
                        Some(next)
                            if next != outer
                                && helpers[next as usize].as_ref().is_some_and(|copy| {
                                    let opens_with_seen = || {
                                        lines[next as usize].iter().flatten().next().is_some_and(|&first| {
                                            !(copy.span.0..=copy.span.1).contains(&first) && seen.contains(&first)
                                        })
                                    };
                                    (line > copy.first || (line == copy.first && opens_with_seen()))
                                        && line <= copy.span.1
                                        && seen.iter().all(|&seen| copy.lines.contains(seen))
                                }) =>
                        {
                            outer = next;
                        }
                        _ => break,
                    }
                }
                if !seen.contains(&line) {
                    seen.push(line);
                }
                at += if opcode.has_aux() { 2 } else { 1 };
            }
            outer
        };
        let literal_line = |literal: u32, line: u32, pc: usize| {
            made_at(pc) != Some(literal as usize) && helpers[literal as usize].as_ref().is_some_and(|copy| copy.lines.contains(line))
        };
        let literal_at = |literals: &[u32], line: u32, opcode: OpCode, pc: usize| {
            if literals.is_empty() {
                return None;
            }
            match innermost(line, opcode, pc) {
                Some(inner) if literals.contains(&inner) => Some(inner),
                _ => literals.iter().copied().find(|&literal| literal_line(literal, line, pc)),
            }
        };
        let mut pc = 0;
        while pc < pcs.len() {
            let Some(instruction) = instructions.get(pc) else { break };
            let opcode = opcode_of(instruction);
            let step = if opcode.has_aux() { 2 } else { 1 };
            let made = made_at(pc).map(|made| made as u32);
            let Some(line) = pcs[pc] else {
                current = None;
                copy_literals.clear();
                pc += step;
                continue;
            };
            let mut through_literal = false;
            if let Some(state) = &mut current
                && (goes_on(state, line, pc, complete) || {
                    through_literal = nested.iter().any(|inner| copy_literals.contains(&inner.0) && literal_line(inner.0, line, pc))
                        || literal_at(&copy_literals, line, opcode, pc).is_some_and(|inner| inner != state.0);
                    through_literal
                })
            {
                let helper = state.0;
                let mut depth = 0;
                while depth < nested.len() && goes_on(&mut nested[depth], line, pc, false) {
                    depth += 1;
                }
                if depth < nested.len() {
                    if let Some(at) = nested.iter().rposition(|state| copy_literals.contains(&state.0))
                        && at > depth
                        && goes_on(&mut nested[at], line, pc, false)
                    {
                        depth = at + 1;
                    } else if literal_at(&copy_literals, line, opcode, pc).is_some_and(|inner| nested.iter().all(|state| state.0 != inner)) {
                        depth = nested.len();
                    }
                }
                nested.truncate(depth);
                let around = nested.last().map_or(helper, |state| state.0);
                let mut nested_in = nested.last().map(|state| state.0);
                if helper_at(line).first() != Some(&around) {
                    let fresh = if through_literal {
                        [literal_at(&copy_literals, line, opcode, pc), innermost(line, opcode, pc)]
                    } else {
                        [innermost(line, opcode, pc).or_else(|| literal_at(&copy_literals, line, opcode, pc)), None]
                    };
                    for inner in fresh.into_iter().flatten() {
                        if inner == helper || nested.iter().any(|state| state.0 == inner) {
                            continue;
                        }
                        if ast::env_flag!("MEDAL_TRACE_COPIES") {
                            let around = nested.last().map_or(helper, |state| state.0);
                            eprintln!("NESTED caller=p{caller_id} outer=p{around} helper=p{inner} pc={pc} line={line} op={opcode:?}");
                        }
                        *copies.nested_copies.entry((caller_id, inner)).or_default() += 1;
                        nested.push(start_copy(inner, line, pc));
                        nested_in = Some(inner);
                    }
                } else if nested.is_empty() && fold_copy(&mut copies, helper, helper, pc) {
                    *copies.copies.entry((caller_id, helper)).or_default() += 1;
                    complete = true;
                }
                if let Some(inner) = nested_in {
                    copies.present.insert((caller_id, inner));
                    for outer in std::iter::once(helper).chain(nested.iter().map(|state| state.0)).filter(|&outer| outer != inner) {
                        copies.nested.insert((caller_id, outer, inner));
                    }
                    fold_copy(&mut copies, inner, helper, pc);
                }
                copy_refs(&mut copies, helper, nested_in, pc);
                copy_literals.extend(made);
                pc += step;
                continue;
            }
            let found = match last_line {
                Some((seen, found)) if seen == line => found,
                _ => {
                    let found = innermost(line, opcode, pc);
                    let reusable = helper_at(line).iter().all(|&id| {
                        spans[id as usize].0 != line
                            && helpers[id as usize].as_ref().is_none_or(|helper| helper.edge_kinds.iter().all(|(edge, _)| *edge != line))
                    });
                    last_line = reusable.then_some((line, found));
                    found
                }
            };
            nested.clear();
            current = found.map(|inner| {
                let helper = enclosing(inner, pc);
                if ast::env_flag!("MEDAL_TRACE_COPIES") {
                    eprintln!("COPY caller=p{caller_id} helper=p{helper} pc={pc} line={line} op={opcode:?}");
                }
                *copies.copies.entry((caller_id, helper)).or_default() += 1;
                copies.present.insert((caller_id, helper));
                if inner != helper {
                    if ast::env_flag!("MEDAL_TRACE_COPIES") {
                        eprintln!("NESTED caller=p{caller_id} outer=p{helper} helper=p{inner} pc={pc} line={line} op={opcode:?}");
                    }
                    *copies.nested_copies.entry((caller_id, inner)).or_default() += 1;
                    copies.present.insert((caller_id, inner));
                    copies.nested.insert((caller_id, helper, inner));
                    nested.push(start_copy(inner, line, pc));
                }
                start_copy(helper, line, pc)
            });
            if current.is_some() {
                copy_literals = std::mem::take(&mut made_recently);
                copy_literals.extend(made);
            } else {
                copy_literals.clear();
                match made {
                    Some(made) => made_recently.push(made),
                    None if ends_statement(instruction) => made_recently.clear(),
                    None => {}
                }
            }
            let opening = nested.last().map(|state| state.0);
            complete = match (current, opening) {
                (Some((helper, ..)), None) => fold_copy(&mut copies, helper, helper, pc),
                (Some((helper, ..)), Some(inner)) => {
                    fold_copy(&mut copies, inner, helper, pc);
                    false
                }
                _ => false,
            };
            if let Some((helper, ..)) = current {
                copy_refs(&mut copies, helper, opening, pc);
            }
            pc += step;
        }
        if folded_any || copied_any {
            folded_callers.push(caller);
        }
    }
    for caller in folded_callers {
        number_references(&functions[caller], |value| {
            *copies.constant_refs.entry((caller as u32, value.to_bits())).or_default() += 1;
        });
    }
    Some(copies)
}

fn folding_helper(function: &Function) -> bool {
    use OpCode::*;
    if function.is_vararg || function.num_parameters == 0 {
        return false;
    }
    let mut operations = 0;
    for instruction in &function.instructions {
        match instruction {
            Instruction::BC { op_code: LOP_RETURN, b: 2, .. } => {}
            Instruction::BC { op_code: LOP_MOVE | LOP_NOP, .. } | Instruction::AD { op_code: LOP_MOVE | LOP_NOP, .. } => {}
            Instruction::BC {
                op_code:
                    LOP_ADD | LOP_SUB | LOP_MUL | LOP_DIV | LOP_MOD | LOP_IDIV | LOP_ADDK | LOP_SUBK | LOP_MULK | LOP_DIVK
                    | LOP_MODK | LOP_IDIVK | LOP_SUBRK | LOP_DIVRK | LOP_MINUS,
                ..
            } => operations += 1,
            _ => return false,
        }
    }
    operations > 0
}

fn loaded_number(instruction: &Instruction, constants: &[Constant]) -> Option<f64> {
    use OpCode::*;
    let index = match instruction {
        Instruction::AD { op_code: LOP_LOADN, d, .. } => return Some(f64::from(*d)),
        Instruction::AD { op_code: LOP_LOADK, d, .. } => usize::try_from(*d).ok()?,
        Instruction::BC { op_code: LOP_LOADKX, aux, .. } => *aux as usize,
        _ => return None,
    };
    match constants.get(index) {
        Some(Constant::Number(value)) => Some(*value),
        _ => None,
    }
}

fn number_references(function: &Function, mut found: impl FnMut(f64)) {
    for instruction in &function.instructions {
        instruction_numbers(instruction, &function.constants, &mut found);
    }
}

fn instruction_numbers(instruction: &Instruction, constants: &[Constant], found: &mut dyn FnMut(f64)) {
    use OpCode::*;
    let constant = |index: usize, found: &mut dyn FnMut(f64)| {
        if let Some(Constant::Number(value)) = constants.get(index) {
            found(*value);
        }
    };
    if let Some(value) = loaded_number(instruction, constants) {
        found(value);
        return;
    }
    {
        match instruction {
            Instruction::BC {
                op_code: LOP_ADDK | LOP_SUBK | LOP_MULK | LOP_DIVK | LOP_MODK | LOP_POWK | LOP_IDIVK | LOP_ANDK | LOP_ORK,
                c,
                ..
            } => constant(usize::from(*c), found),
            Instruction::BC { op_code: LOP_SUBRK | LOP_DIVRK, b, .. } => constant(usize::from(*b), found),
            Instruction::BC { op_code: LOP_GETTABLEN | LOP_SETTABLEN, c, .. } => found(f64::from(*c) + 1.0),
            Instruction::AD { op_code: LOP_JUMPXEQKN, aux, .. } => constant((*aux & 0x00FF_FFFF) as usize, found),
            Instruction::AD { op_code: LOP_DUPTABLE, d, .. } => {
                if let Ok(index) = usize::try_from(*d)
                    && let Some(Constant::TableWithConstants(entries)) = constants.get(index)
                {
                    for &(_, value) in entries {
                        if let Ok(value) = usize::try_from(value) {
                            constant(value, found);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn line_range(lines: &[Option<u32>]) -> Option<(u32, u32)> {
    lines.iter().flatten().fold(None, |range, &line| match range {
        None => Some((line, line)),
        Some((min, max)) => Some((min.min(line), max.max(line))),
    })
}

struct LineSet {
    min: u32,
    bits: Vec<u64>,
}

impl LineSet {
    fn new(lines: &[Option<u32>], (min, max): (u32, u32)) -> LineSet {
        let mut bits = vec![0u64; ((max - min) as usize >> 6) + 1];
        for &line in lines.iter().flatten() {
            let at = (line - min) as usize;
            bits[at >> 6] |= 1 << (at & 63);
        }
        LineSet { min, bits }
    }

    fn contains(&self, line: u32) -> bool {
        line.checked_sub(self.min).is_some_and(|at| {
            let at = at as usize;
            self.bits.get(at >> 6).is_some_and(|word| word & (1 << (at & 63)) != 0)
        })
    }

}

fn reads_previous_result(instructions: &[Instruction], pc: usize) -> bool {
    use OpCode::*;
    let previous = match pc.checked_sub(1).and_then(|before| instructions.get(before)) {
        Some(Instruction::BC { op_code: LOP_NOP, .. }) => pc.checked_sub(2).and_then(|before| instructions.get(before)),
        other => other,
    };
    let written = match previous {
        Some(Instruction::BC { op_code, a, .. } | Instruction::AD { op_code, a, .. })
            if !matches!(
                op_code,
                LOP_JUMP | LOP_JUMPBACK | LOP_JUMPIF | LOP_JUMPIFNOT | LOP_JUMPIFEQ | LOP_JUMPIFNOTEQ | LOP_JUMPIFLE
                    | LOP_JUMPIFNOTLE | LOP_JUMPIFLT | LOP_JUMPIFNOTLT | LOP_JUMPXEQKNIL | LOP_JUMPXEQKB | LOP_JUMPXEQKN
                    | LOP_JUMPXEQKS | LOP_SETTABLE | LOP_SETTABLEKS | LOP_SETTABLEN | LOP_SETGLOBAL | LOP_SETUPVAL
                    | LOP_RETURN | LOP_NOP | LOP_COVERAGE
            ) =>
        {
            *a
        }
        _ => return false,
    };
    match instructions.get(pc) {
        Some(Instruction::BC { op_code, a, b, c, .. }) => match op_code {
            LOP_ADD | LOP_SUB | LOP_MUL | LOP_DIV | LOP_MOD | LOP_POW | LOP_IDIV | LOP_AND | LOP_OR => *b == written || *c == written,
            LOP_ADDK | LOP_SUBK | LOP_MULK | LOP_DIVK | LOP_MODK | LOP_POWK | LOP_IDIVK | LOP_ANDK | LOP_ORK | LOP_NOT | LOP_MINUS
            | LOP_LENGTH | LOP_GETTABLEKS | LOP_GETTABLEN | LOP_NAMECALL => *b == written,
            LOP_SUBRK | LOP_DIVRK => *c == written,
            LOP_GETTABLE => *b == written || *c == written,
            LOP_CALL | LOP_CALLFB => {
                let last = if *b == 0 { u8::MAX } else { a.saturating_add(*b - 1) };
                (*a..=last).contains(&written)
            }
            LOP_CONCAT => (*b..=*c).contains(&written),
            _ => false,
        },
        Some(Instruction::AD { op_code, a, aux, .. }) => match op_code {
            LOP_JUMPIF | LOP_JUMPIFNOT | LOP_JUMPXEQKNIL | LOP_JUMPXEQKB | LOP_JUMPXEQKN | LOP_JUMPXEQKS => *a == written,
            LOP_JUMPIFEQ | LOP_JUMPIFNOTEQ | LOP_JUMPIFLE | LOP_JUMPIFNOTLE | LOP_JUMPIFLT | LOP_JUMPIFNOTLT => {
                *a == written || *aux == written as u32
            }
            _ => false,
        },
        _ => false,
    }
}

fn scalar_body(instructions: &[Instruction]) -> bool {
    use OpCode::*;
    if instructions.len() > 128 { return false; }
    let mut operations = 0;
    let mut returns = 0;
    for instruction in instructions {
        let opcode = match instruction {
            Instruction::BC { op_code, .. } | Instruction::AD { op_code, .. }
            | Instruction::E { op_code, .. } => *op_code,
        };
        match opcode {
            LOP_RETURN => {
                if !matches!(instruction, Instruction::BC { b: 2, .. }) { return false; }
                returns += 1;
            }
            LOP_ADD | LOP_SUB | LOP_MUL | LOP_DIV | LOP_MOD | LOP_POW
            | LOP_ADDK | LOP_SUBK | LOP_MULK | LOP_DIVK | LOP_MODK | LOP_POWK
            | LOP_SUBRK | LOP_DIVRK | LOP_IDIV | LOP_IDIVK
            | LOP_AND | LOP_OR | LOP_ANDK | LOP_ORK | LOP_NOT | LOP_MINUS
            | LOP_JUMPIFEQ | LOP_JUMPIFLE | LOP_JUMPIFLT | LOP_JUMPIFNOTEQ
            | LOP_JUMPIFNOTLE | LOP_JUMPIFNOTLT | LOP_JUMPXEQKNIL
            | LOP_JUMPXEQKB | LOP_JUMPXEQKN | LOP_JUMPXEQKS => operations += 1,
            LOP_NOP | LOP_LOADNIL | LOP_LOADB | LOP_LOADN | LOP_LOADK
            | LOP_LOADKX | LOP_MOVE | LOP_JUMP | LOP_JUMPIF | LOP_JUMPIFNOT
            | LOP_JUMPX | LOP_COVERAGE => {}
            _ => return false,
        }
    }
    returns > 0 && operations >= 3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bc(op_code: OpCode, b: u8) -> Instruction {
        Instruction::BC { op_code, a: 0, b, c: 0, aux: 0 }
    }

    fn prototype(line_defined: usize, opcodes: &[OpCode]) -> Function {
        Function { max_stack_size: 8, num_parameters: 1, num_upvalues: 0, is_vararg: false, flags: 0,
            instructions: opcodes.iter().map(|&op_code| bc(op_code, 0)).collect(), constants: vec![], functions: vec![],
            line_defined, function_name: 0, line_gap_log2: None, line_info_delta: None, abs_line_info_delta: None,
            has_debug_info: false, debug_locals: vec![], debug_upvalue_name_indices: vec![], type_info: None }
    }

    #[test]
    fn copies_are_counted_per_caller_and_never_in_the_statement_defining_a_helper() {
        use OpCode::*;
        let helper = prototype(1, &[LOP_JUMPIFNOT, LOP_CALL, LOP_RETURN]);
        let caller = prototype(5, &[LOP_GETUPVAL, LOP_JUMPIFNOT, LOP_CALL, LOP_GETUPVAL, LOP_JUMPIFNOT, LOP_CALL, LOP_RETURN]);
        let chunk = prototype(1, &[LOP_GETUPVAL, LOP_NEWCLOSURE, LOP_MOVE, LOP_GETUPVAL, LOP_NEWCLOSURE, LOP_RETURN]);
        let lines = vec![
            vec![Some(2), Some(2), Some(3)],
            vec![Some(6), Some(2), Some(2), Some(7), Some(2), Some(2), Some(8)],
            vec![Some(1), Some(1), Some(1), Some(5), Some(5), Some(9)],
        ];
        let copies = inlined_copies(&[helper, caller, chunk], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
        assert_eq!(copies.copies(None, 0), 0);
        assert_eq!(copies.copies(None, 1), 0);
        assert!(copies.present(Some(1), 0) && !copies.present(None, 0));
        assert!(inlined_copies(&[prototype(1, &[LOP_RETURN]), prototype(1, &[LOP_RETURN])], &[vec![], vec![]], 1).is_none());
    }

    #[test]
    fn code_sharing_a_helper_line_is_no_copy() {
        use OpCode::*;
        let reset = prototype(1, &[LOP_LOADN, LOP_SETTABLEKS, LOP_RETURN]);
        let chunk = prototype(1, &[LOP_NEWCLOSURE, LOP_GETIMPORT, LOP_LOADK, LOP_CALL, LOP_GETIMPORT, LOP_RETURN]);
        let lines = vec![vec![Some(2), Some(2), Some(3)], vec![Some(1), Some(3), Some(3), Some(3), Some(4), Some(5)]];
        let copies = inlined_copies(&[reset, chunk], &lines, 1).unwrap();
        assert_eq!(copies.copies(None, 0), 0);
        assert!(!copies.present(None, 0));

        let inc = prototype(1, &[LOP_ADDK, LOP_RETURN]);
        let dbl = prototype(1, &[LOP_MULK, LOP_RETURN]);
        let run = prototype(2, &[LOP_MULK, LOP_ADDK, LOP_RETURN]);
        let chunk = prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let lines = vec![vec![Some(1), Some(1)], vec![Some(1), Some(1)], vec![Some(1), Some(4), Some(5)], vec![Some(1), Some(1), Some(2), Some(7)]];
        let copies = inlined_copies(&[inc, dbl, run, chunk], &lines, 3).unwrap();
        assert_eq!((copies.copies(Some(2), 0), copies.copies(Some(2), 1)), (0, 1));
    }

    #[test]
    fn making_a_helper_is_no_copy_of_it() {
        use OpCode::*;
        let f = prototype(2, &[LOP_MULK, LOP_RETURN]);
        let mut pair = prototype(1, &[LOP_NEWCLOSURE, LOP_RETURN]);
        pair.functions = vec![0];
        let mut run = prototype(5, &[LOP_NEWCLOSURE, LOP_MULK, LOP_CALL, LOP_RETURN]);
        run.functions = vec![0];
        let chunk = prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let lines = vec![vec![Some(2), Some(2)], vec![Some(2), Some(4)], vec![Some(2), Some(7), Some(8), Some(9)], vec![Some(1), Some(5), Some(10)]];
        let copies = inlined_copies(&[f, pair, run, chunk], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 0), 0);
    }

    #[test]
    fn forged_lines_give_no_evidence_instead_of_tables_as_large_as_the_lines_they_name() {
        use OpCode::*;
        let helper = || prototype(1, &[LOP_JUMPIFNOT, LOP_CALL, LOP_RETURN]);
        let caller = || prototype(5, &[LOP_GETUPVAL, LOP_JUMPIFNOT, LOP_CALL, LOP_RETURN]);
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let honest = vec![vec![Some(2), Some(2), Some(3)], vec![Some(6), Some(2), Some(2), Some(7)], vec![Some(1), Some(5), Some(9)]];
        assert_eq!(inlined_copies(&[helper(), caller(), chunk()], &honest, 2).unwrap().copies(Some(1), 0), 1);
        let mut last = honest.clone();
        last[0][2] = Some(2_000_000_000);
        assert!(inlined_copies(&[helper(), caller(), chunk()], &last, 2).is_none());
        let mut caller_line = honest.clone();
        caller_line[1][3] = Some(2_000_000_000);
        assert!(inlined_copies(&[helper(), caller(), chunk()], &caller_line, 2).is_none());
        assert!(inlined_copies(&[prototype(2_000_000_000, &[LOP_JUMPIFNOT, LOP_CALL, LOP_RETURN]), caller(), chunk()], &honest, 2).is_none());
        let wide: Vec<Function> = (0..4).map(|_| helper()).chain([chunk()]).collect();
        let ranges: Vec<Vec<Option<u32>>> = (0..4).map(|_| vec![Some(1), Some(3_000_000), Some(3_000_001)]).chain([vec![Some(1), Some(1), Some(1)]]).collect();
        assert!(inlined_copies(&wide, &ranges, 4).is_none());
        assert!(inlined_prototypes(&[helper(), caller(), chunk()], &last).0.iter().all(|inlined| !inlined));
    }

    #[test]
    fn copies_of_a_one_line_helper_back_to_back_are_told_apart_from_the_code_using_them() {
        use OpCode::*;
        let op = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let with = |line_defined, instructions: Vec<Instruction>| Function { instructions, ..prototype(line_defined, &[]) };
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let lerp = prototype(1, &[LOP_SUB, LOP_MUL, LOP_ADD, LOP_RETURN]);
        let caller = with(4, vec![
            op(LOP_SUB, 4, 1, 0), op(LOP_MUL, 4, 4, 2), op(LOP_ADD, 3, 0, 4),
            op(LOP_SUB, 5, 1, 0), op(LOP_MULK, 5, 5, 0), op(LOP_ADD, 4, 0, 5),
            op(LOP_JUMPIFNOT, 4, 0, 0), op(LOP_RETURN, 0, 1, 0),
        ]);
        let lines = vec![
            vec![Some(2), Some(2), Some(2), Some(2)],
            vec![Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(6)],
            vec![Some(1), Some(4), Some(7)],
        ];
        let copies = inlined_copies(&[lerp, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
        let ratio = prototype(1, &[LOP_ADD, LOP_DIV, LOP_RETURN]);
        let caller = with(4, vec![
            op(LOP_JUMPIFNOT, 2, 0, 0), op(LOP_ADD, 5, 1, 0), op(LOP_DIV, 4, 0, 5), op(LOP_JUMPIF, 4, 0, 0),
            op(LOP_ADD, 5, 0, 1), op(LOP_DIV, 4, 1, 5), op(LOP_ADDK, 3, 4, 0), op(LOP_RETURN, 3, 2, 0),
        ]);
        let lines = vec![
            vec![Some(2), Some(2), Some(2)],
            vec![Some(5), Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(2)],
            vec![Some(1), Some(4), Some(7)],
        ];
        let copies = inlined_copies(&[ratio, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
        let one = prototype(1, &[LOP_MULK, LOP_RETURN]);
        let caller = with(4, vec![op(LOP_MULK, 2, 0, 0), op(LOP_MULK, 3, 0, 0), op(LOP_MULK, 4, 3, 0), op(LOP_RETURN, 2, 3, 0)]);
        let lines = vec![vec![Some(2), Some(2)], vec![Some(2), Some(2), Some(2), Some(5)], vec![Some(1), Some(4), Some(7)]];
        let copies = inlined_copies(&[one, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
    }

    #[test]
    fn a_copy_inside_another_copy_goes_with_it() {
        use OpCode::*;
        let inner = prototype(1, &[LOP_NOT, LOP_RETURN]);
        let outer = prototype(4, &[LOP_GETUPVAL, LOP_NOT, LOP_CALL, LOP_RETURN]);
        let caller = prototype(9, &[LOP_LOADN, LOP_GETUPVAL, LOP_NOT, LOP_CALL, LOP_RETURN]);
        let chunk = prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let lines = vec![
            vec![Some(2), Some(2)],
            vec![Some(5), Some(2), Some(6), Some(7)],
            vec![Some(10), Some(5), Some(2), Some(6), Some(11)],
            vec![Some(1), Some(4), Some(9), Some(12)],
        ];
        let copies = inlined_copies(&[inner, outer, caller, chunk], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 1);
        assert_eq!(copies.copies(Some(2), 1), 1);
        assert_eq!(copies.copies(Some(2), 0), 0);
        assert!(copies.present(Some(2), 0));
        assert!(copies.nested(Some(2), 1, 0));
    }

    #[test]
    fn a_literal_argument_called_in_a_copy_is_inside_it() {
        use OpCode::*;
        let op = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let closure = |d| Instruction::AD { op_code: LOP_NEWCLOSURE, a: 1, d, aux: 0 };
        let with = |line_defined, instructions: Vec<Instruction>, functions: Vec<usize>| Function { instructions, functions, ..prototype(line_defined, &[]) };
        let activate = prototype(1, &[LOP_GETIMPORT, LOP_CALL, LOP_CALL, LOP_JUMPIFNOT, LOP_SETTABLEKS, LOP_RETURN]);
        let literal = prototype(8, &[LOP_GETUPVAL, LOP_LOADK, LOP_CALL, LOP_RETURN]);
        let caller = with(7, vec![
            closure(0), op(LOP_GETIMPORT, 2, 0, 0), op(LOP_CALL, 2, 1, 2),
            op(LOP_GETUPVAL, 3, 0, 0), op(LOP_LOADK, 4, 0, 0), op(LOP_CALL, 3, 2, 2),
            op(LOP_JUMPIFNOT, 3, 1, 0), op(LOP_SETTABLEKS, 2, 0, 0), op(LOP_RETURN, 3, 2, 0),
        ], vec![1]);
        let chunk = with(1, vec![closure(0), closure(1), op(LOP_RETURN, 0, 1, 0)], vec![0, 2]);
        let lines = vec![
            vec![Some(2), Some(3), Some(3), Some(4), Some(5), Some(6)],
            vec![Some(9), Some(9), Some(9), Some(9)],
            vec![Some(8), Some(2), Some(2), Some(9), Some(9), Some(9), Some(4), Some(5), Some(11)],
            vec![Some(1), Some(7), Some(13)],
        ];
        let copies = inlined_copies(&[activate, literal, caller, chunk], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 0), 1);
        assert_eq!(copies.copies(Some(2), 1), 0);
        assert_eq!(copies.nested_copies.get(&(2, 1)), Some(&1));
        assert!(copies.present(Some(2), 1));
        let inner = prototype(2, &[LOP_GETUPVAL, LOP_CALL, LOP_RETURN]);
        let finalize = with(1, vec![closure(0), op(LOP_CAPTURE, 0, 0, 0), op(LOP_RETURN, 1, 2, 0)], vec![0]);
        let caller = with(5, vec![
            closure(0), op(LOP_CAPTURE, 0, 0, 0), closure(0), op(LOP_CAPTURE, 0, 1, 0),
            op(LOP_CALL, 0, 3, 1), op(LOP_RETURN, 0, 1, 0),
        ], vec![0]);
        let chunk = with(1, vec![closure(0), closure(1), op(LOP_RETURN, 0, 1, 0)], vec![1, 2]);
        let lines = vec![
            vec![Some(2), Some(2), Some(2)],
            vec![Some(2), Some(2), Some(2)],
            vec![Some(2), Some(2), Some(2), Some(2), Some(6), Some(7)],
            vec![Some(1), Some(5), Some(9)],
        ];
        let copies = inlined_copies(&[inner, finalize, caller, chunk], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 1), 2);
    }

    #[test]
    fn a_copy_opening_with_a_copy_it_inlines_holds_it() {
        use OpCode::*;
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let trim = || prototype(1, &[LOP_NOT, LOP_RETURN]);
        let parse = || prototype(4, &[LOP_NOT, LOP_ADD, LOP_RETURN]);
        let parse_lines = vec![Some(2), Some(6), Some(7)];
        let caller = prototype(9, &[LOP_LOADN, LOP_NOT, LOP_ADD, LOP_RETURN]);
        let lines = vec![vec![Some(2), Some(2)], parse_lines.clone(), vec![Some(10), Some(2), Some(6), Some(11)], vec![Some(1), Some(4), Some(9), Some(12)]];
        let copies = inlined_copies(&[trim(), parse(), caller, chunk()], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 1), 1);
        assert_eq!(copies.copies(Some(2), 0), 0);
        assert_eq!(copies.nested_copies.get(&(2, 0)), Some(&1));
        let op = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let caller = Function {
            instructions: vec![op(LOP_LOADN, 1, 0, 0), op(LOP_NOT, 2, 0, 0), op(LOP_NOT, 3, 1, 0), op(LOP_ADD, 4, 3, 3), op(LOP_RETURN, 0, 1, 0)],
            ..prototype(9, &[])
        };
        let lines = vec![vec![Some(2), Some(2)], parse_lines, vec![Some(10), Some(2), Some(2), Some(6), Some(11)], vec![Some(1), Some(4), Some(9), Some(12)]];
        let copies = inlined_copies(&[trim(), parse(), caller, chunk()], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 1), 1);
        assert_eq!(copies.copies(Some(2), 0), 1);
    }

    #[test]
    fn a_literal_s_definition_line_and_a_caller_s_end_are_no_copy() {
        use OpCode::*;
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let literal = prototype(3, &[LOP_GETUPVAL, LOP_CALL, LOP_RETURN]);
        let caller = prototype(1, &[LOP_GETUPVAL, LOP_NAMECALL, LOP_CALL, LOP_RETURN]);
        let lines = vec![vec![Some(4), Some(4), Some(5)], vec![Some(2), Some(3), Some(3), Some(6)], vec![Some(1), Some(1), Some(7)]];
        let copies = inlined_copies(&[literal, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 0);
        assert!(!copies.present(Some(1), 0));
        let caller = prototype(1, &[LOP_GETUPVAL, LOP_CALL, LOP_RETURN]);
        let sibling = prototype(3, &[LOP_RETURN]);
        let lines = vec![vec![Some(2), Some(2), Some(3)], vec![Some(3)], vec![Some(1), Some(1), Some(5)]];
        let copies = inlined_copies(&[caller, sibling, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(0), 1), 0);
    }

    #[test]
    fn line_info_shows_a_function_inlined_into_another() {
        use OpCode::*;
        let helper = || prototype(1, &[LOP_GETIMPORT, LOP_ADDK, LOP_RETURN]);
        let caller = || prototype(5, &[LOP_GETIMPORT, LOP_GETIMPORT, LOP_ADDK, LOP_RETURN]);
        let chunk = || prototype(1, &[LOP_GETIMPORT, LOP_NEWCLOSURE, LOP_CALL, LOP_RETURN]);
        let lines = vec![
            vec![Some(1), Some(2), Some(3)],
            vec![Some(6), Some(2), Some(3), Some(7)],
            vec![Some(1), Some(1), Some(1), Some(8)],
        ];
        assert_eq!(inlined_prototypes(&[helper(), caller(), chunk()], &lines).0, vec![true, false, false]);
        let lines = vec![lines[0].clone(), vec![Some(6), Some(6), Some(7), Some(7)], lines[2].clone()];
        assert_eq!(inlined_prototypes(&[helper(), caller(), chunk()], &lines).0, vec![false, false, false]);
        assert_eq!(inlined_prototypes(&[helper(), chunk()], &[vec![], vec![]]).0, vec![false, false]);
    }

    #[test]
    fn fully_folded_copies_are_counted_per_value_and_every_reference_beside() {
        use OpCode::*;
        let bc = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let ad = |op_code, a, d| Instruction::AD { op_code, a, d, aux: 0 };
        let with = |line_defined, instructions: Vec<Instruction>, constants: Vec<Constant>| Function {
            instructions,
            constants,
            ..prototype(line_defined, &[])
        };
        let frames = with(1, vec![bc(LOP_DIVK, 1, 0, 0), bc(LOP_RETURN, 1, 2, 0)], vec![Constant::Number(60.0)]);
        let nop = || bc(LOP_NOP, 0, 0, 0);
        let linear = with(4, vec![bc(LOP_NEWTABLE, 1, 0, 0), nop(), bc(LOP_DIVK, 2, 0, 0), bc(LOP_SETTABLEKS, 2, 1, 0), nop(), bc(LOP_RETURN, 1, 2, 0)], vec![]);
        let caller = with(8, vec![
            ad(LOP_LOADK, 1, 0),
            ad(LOP_LOADK, 1, 0),
            bc(LOP_NEWTABLE, 1, 0, 0), nop(), ad(LOP_LOADK, 2, 0), bc(LOP_SETTABLEKS, 2, 1, 0), nop(), bc(LOP_CALL, 0, 2, 1),
            ad(LOP_LOADK, 1, 1), ad(LOP_LOADK, 2, 1),
            bc(LOP_MULK, 3, 0, 0),
            bc(LOP_RETURN, 0, 1, 0),
        ], vec![Constant::Number(0.25), Constant::Number(0.5)]);
        let chunk = prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let lines = vec![
            vec![Some(2), Some(2)],
            vec![Some(5), Some(5), Some(2), Some(5), Some(5), Some(6)],
            vec![Some(2), Some(9), Some(5), Some(5), Some(2), Some(5), Some(5), Some(9), Some(2), Some(2), Some(10), Some(11)],
            vec![Some(1), Some(4), Some(8), Some(12)],
        ];
        let copies = inlined_copies(&[frames, linear, caller, chunk], &lines, 3).unwrap();
        let quarter = 0.25f64.to_bits();
        let half = 0.5f64.to_bits();
        let counted = |helper: u32, bits: u64| copies.constant_copies.get(&(2, helper, bits)).copied().unwrap_or_default();
        assert_eq!(counted(0, quarter), ast::deinline::evidence::ConstantCopies { outermost: 1, nested: 1 });
        assert_eq!(counted(0, half), ast::deinline::evidence::ConstantCopies { outermost: 2, nested: 0 });
        assert_eq!(copies.constant_refs.get(&(2, quarter)), Some(&4), "two copies, a load and a MULK by hand");
        assert_eq!(copies.constant_refs.get(&(2, half)), Some(&2));
        assert_eq!(copies.copies(Some(2), 0), 3);
        assert_eq!(copies.copies(Some(2), 1), 1);
        assert!(copies.constant_copies.keys().all(|&(caller, ..)| caller == 2));
    }

    #[test]
    fn folded_copies_end_where_they_load_and_functions_made_of_copies_hold_theirs() {
        use OpCode::*;
        let bc = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let ad = |op_code, a, d| Instruction::AD { op_code, a, d, aux: 0 };
        let with = |line_defined, instructions: Vec<Instruction>, constants: Vec<Constant>| Function {
            instructions,
            constants,
            ..prototype(line_defined, &[])
        };
        let frames = || with(1, vec![bc(LOP_DIVK, 1, 0, 0), bc(LOP_RETURN, 1, 2, 0)], vec![Constant::Number(60.0)]);
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        for instructions in [
            vec![bc(LOP_DIVK, 1, 0, 0), ad(LOP_LOADK, 2, 0), bc(LOP_RETURN, 1, 3, 0)],
            vec![ad(LOP_LOADK, 2, 0), bc(LOP_DIVK, 1, 0, 0), bc(LOP_RETURN, 1, 3, 0)],
        ] {
            let caller = with(10, instructions, vec![Constant::Number(1.5)]);
            let lines = vec![vec![Some(2), Some(2)], vec![Some(2), Some(2), Some(2)], vec![Some(1), Some(10), Some(12)]];
            let copies = inlined_copies(&[frames(), caller, chunk()], &lines, 2).unwrap();
            assert_eq!(copies.copies(Some(1), 0), 2);
            assert_eq!(copies.constant_copies.get(&(1, 0, 1.5f64.to_bits())).map(|counted| counted.outermost), Some(1));
        }
        let caller = with(10, vec![ad(LOP_LOADK, 2, 0), bc(LOP_RETURN, 2, 2, 0)], vec![Constant::Number(1.5)]);
        let lines = vec![vec![Some(2), Some(2)], vec![Some(2), Some(2)], vec![Some(1), Some(10), Some(12)]];
        let copies = inlined_copies(&[frames(), caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 1);
        let loads = with(1, vec![ad(LOP_LOADN, 1, 2), bc(LOP_DIV, 1, 1, 0), bc(LOP_RETURN, 1, 2, 0)], vec![]);
        let pow = with(1, vec![bc(LOP_POWK, 1, 0, 0), bc(LOP_RETURN, 1, 2, 0)], vec![Constant::Number(2.0)]);
        for helper in [loads, pow] {
            let caller = with(10, vec![ad(LOP_LOADN, 2, 9), bc(LOP_RETURN, 2, 2, 0)], vec![]);
            let lines = vec![vec![Some(2); helper.instructions.len()], vec![Some(2), Some(11)], vec![Some(1), Some(10), Some(12)]];
            let copies = inlined_copies(&[helper, caller, chunk()], &lines, 2).unwrap();
            assert!(copies.constant_copies.is_empty());
        }
    }

    #[test]
    fn copies_back_to_back_split_without_the_return_and_with_folded_operations() {
        use OpCode::*;
        let bc = |op_code, a, b, c| Instruction::BC { op_code, a, b, c, aux: 0 };
        let with = |line_defined, instructions: Vec<Instruction>| Function { instructions, ..prototype(line_defined, &[]) };
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let fade = with(1, vec![bc(LOP_SUBRK, 2, 0, 1), bc(LOP_SETTABLE, 2, 0, 0), bc(LOP_MULK, 2, 1, 0), bc(LOP_SETTABLE, 2, 0, 0), bc(LOP_RETURN, 0, 1, 0)]);
        let caller = with(6, vec![
            Instruction::AD { op_code: LOP_LOADN, a: 3, d: 5, aux: 0 }, bc(LOP_SETTABLE, 3, 0, 0), Instruction::AD { op_code: LOP_LOADN, a: 3, d: 5, aux: 0 }, bc(LOP_SETTABLE, 3, 0, 0),
            Instruction::AD { op_code: LOP_LOADN, a: 3, d: 5, aux: 0 }, bc(LOP_SETTABLE, 3, 1, 0), Instruction::AD { op_code: LOP_LOADN, a: 3, d: 5, aux: 0 }, bc(LOP_SETTABLE, 3, 1, 0),
            bc(LOP_SUBRK, 3, 0, 2), bc(LOP_SETTABLE, 3, 2, 0), bc(LOP_MULK, 3, 2, 0), bc(LOP_SETTABLE, 3, 2, 0),
            bc(LOP_RETURN, 0, 1, 0),
        ]);
        let lines = vec![
            vec![Some(2), Some(2), Some(3), Some(3), Some(4)],
            vec![Some(2), Some(2), Some(3), Some(3), Some(2), Some(2), Some(3), Some(3), Some(2), Some(2), Some(3), Some(3), Some(7)],
            vec![Some(1), Some(6), Some(8)],
        ];
        let copies = inlined_copies(&[fade, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 3);
        let map = with(1, vec![
            bc(LOP_SUB, 5, 0, 1), bc(LOP_SUB, 6, 4, 3), bc(LOP_MUL, 5, 5, 6), bc(LOP_SUB, 6, 2, 1), bc(LOP_DIV, 5, 5, 6),
            bc(LOP_ADD, 5, 5, 3), bc(LOP_RETURN, 5, 2, 0),
        ]);
        let caller = with(4, vec![
            bc(LOP_SUBK, 2, 0, 0), bc(LOP_MULK, 2, 2, 1), bc(LOP_DIVK, 2, 2, 2), bc(LOP_ADDK, 2, 2, 3),
            bc(LOP_SUBK, 3, 0, 4), bc(LOP_MULK, 3, 3, 5), bc(LOP_DIVK, 3, 3, 4), bc(LOP_ADDK, 3, 3, 6),
            bc(LOP_RETURN, 2, 3, 0),
        ]);
        let lines = vec![vec![Some(2); 7], vec![Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(2), Some(5)], vec![Some(1), Some(4), Some(7)]];
        let copies = inlined_copies(&[map, caller, chunk()], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
    }

    #[test]
    fn copies_whose_first_or_last_lines_folded_away_are_told_apart() {
        use OpCode::*;
        let chunk = || prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN]);
        let add = prototype(1, &[LOP_GETUPVAL, LOP_CALL, LOP_SETTABLEKS, LOP_NOP, LOP_JUMPIFNOT, LOP_SETTABLEKS, LOP_NOP, LOP_RETURN]);
        let caller = prototype(7, &[LOP_GETUPVAL, LOP_CALL, LOP_SETTABLEKS, LOP_NOP, LOP_GETUPVAL, LOP_CALL, LOP_SETTABLEKS, LOP_NOP, LOP_RETURN]);
        let lines = vec![
            vec![Some(2), Some(2), Some(3), Some(3), Some(4), Some(4), Some(4), Some(5)],
            vec![Some(2), Some(2), Some(3), Some(3), Some(2), Some(2), Some(3), Some(3), Some(8)],
            vec![Some(1), Some(7), Some(9)],
        ];
        let copies = inlined_copies(&[add, caller, prototype(1, &[LOP_NEWCLOSURE, LOP_NEWCLOSURE, LOP_RETURN])], &lines, 2).unwrap();
        assert_eq!(copies.copies(Some(1), 0), 2);
        let next = prototype(1, &[LOP_GETUPVAL, LOP_CALL, LOP_RETURN]);
        let jitter = prototype(4, &[LOP_MINUS, LOP_GETUPVAL, LOP_CALL, LOP_ADD, LOP_RETURN]);
        let caller = prototype(8, &[LOP_GETUPVAL, LOP_CALL, LOP_ADD, LOP_RETURN]);
        let lines = vec![
            vec![Some(2), Some(2), Some(2)],
            vec![Some(5), Some(2), Some(2), Some(6), Some(6)],
            vec![Some(2), Some(2), Some(6), Some(9)],
            vec![Some(1), Some(4), Some(8), Some(10)],
        ];
        let copies = inlined_copies(&[next, jitter, caller, chunk()], &lines, 3).unwrap();
        assert_eq!(copies.copies(Some(2), 1), 1);
        assert_eq!(copies.copies(Some(2), 0), 0);
        assert_eq!(copies.nested_copies.get(&(2, 0)), Some(&1));
        assert!(copies.nested(Some(2), 1, 0));
    }

    #[test]
    fn scalar_candidate_requires_cost_and_fixed_return_arity() {
        use OpCode::*;
        let mut body = vec![bc(LOP_MULK, 0), bc(LOP_ADDK, 0), bc(LOP_MULK, 0), bc(LOP_RETURN, 2)];
        assert!(scalar_body(&body));
        for arity in [0, 1, 3] {
            body[3] = bc(LOP_RETURN, arity);
            assert!(!scalar_body(&body));
        }
        assert!(!scalar_body(&[bc(LOP_ADDK, 0), bc(LOP_RETURN, 2)]));
    }

    #[test]
    fn calls_captures_storage_loops_and_budget_refuse() {
        use OpCode::*;
        let base = vec![bc(LOP_MULK, 0), bc(LOP_ADDK, 0), bc(LOP_MULK, 0), bc(LOP_RETURN, 2)];
        for opcode in [LOP_CALL, LOP_GETUPVAL, LOP_GETTABLE, LOP_SETGLOBAL, LOP_NEWCLOSURE, LOP_FORNLOOP, LOP_JUMPBACK] {
            let mut body = base.clone();
            body.insert(0, bc(opcode, 0));
            assert!(!scalar_body(&body), "{opcode:?}");
        }
        let mut body = base;
        body.resize(129, bc(LOP_NOP, 0));
        assert!(!scalar_body(&body));
    }
}
