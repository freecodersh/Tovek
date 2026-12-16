use num_enum::TryFromPrimitive;

#[repr(u8)]
#[derive(Debug, TryFromPrimitive, Eq, PartialEq, Copy, Clone)]
#[allow(non_camel_case_types)]
pub enum OpCode {
    LOP_NOP,

    LOP_BREAK,

    LOP_LOADNIL,

    LOP_LOADB,

    LOP_LOADN,

    LOP_LOADK,

    LOP_MOVE,

    LOP_GETGLOBAL,

    LOP_SETGLOBAL,

    LOP_GETUPVAL,

    LOP_SETUPVAL,

    LOP_CLOSEUPVALS,

    LOP_GETIMPORT,

    LOP_GETTABLE,

    LOP_SETTABLE,

    LOP_GETTABLEKS,

    LOP_SETTABLEKS,

    LOP_GETTABLEN,

    LOP_SETTABLEN,

    LOP_NEWCLOSURE,

    LOP_NAMECALL,

    LOP_CALL,

    LOP_RETURN,

    LOP_JUMP,

    LOP_JUMPBACK,

    LOP_JUMPIF,

    LOP_JUMPIFNOT,

    LOP_JUMPIFEQ,
    LOP_JUMPIFLE,
    LOP_JUMPIFLT,
    LOP_JUMPIFNOTEQ,
    LOP_JUMPIFNOTLE,
    LOP_JUMPIFNOTLT,

    LOP_ADD,
    LOP_SUB,
    LOP_MUL,
    LOP_DIV,
    LOP_MOD,
    LOP_POW,

    LOP_ADDK,
    LOP_SUBK,
    LOP_MULK,
    LOP_DIVK,
    LOP_MODK,
    LOP_POWK,

    LOP_AND,
    LOP_OR,

    LOP_ANDK,
    LOP_ORK,

    LOP_CONCAT,

    LOP_NOT,
    LOP_MINUS,
    LOP_LENGTH,

    LOP_NEWTABLE,

    LOP_DUPTABLE,

    LOP_SETLIST,

    LOP_FORNPREP,

    LOP_FORNLOOP,

    LOP_FORGLOOP,

    LOP_FORGPREP_INEXT,

    LOP_FASTCALL3,

    LOP_FORGPREP_NEXT,

    LOP_NATIVECALL,

    LOP_GETVARARGS,

    LOP_DUPCLOSURE,

    LOP_PREPVARARGS,

    LOP_LOADKX,

    LOP_JUMPX,

    LOP_FASTCALL,

    LOP_COVERAGE,

    LOP_CAPTURE,

    LOP_SUBRK,
    LOP_DIVRK,

    LOP_FASTCALL1,

    LOP_FASTCALL2,

    LOP_FASTCALL2K,

    LOP_FORGPREP,

    LOP_JUMPXEQKNIL,
    LOP_JUMPXEQKB,

    LOP_JUMPXEQKN,
    LOP_JUMPXEQKS,

    LOP_IDIV,

    LOP_IDIVK,

    LOP_GETUDATAKS,

    LOP_SETUDATAKS,

    LOP_NAMECALLUDATA,

    LOP_NEWCLASSMEMBER,

    LOP_CALLFB,

    LOP_CMPPROTO,

    LOP_FASTPCALL,

    LOP__COUNT,
}

const _: () = assert!(
    OpCode::LOP_IDIVK as u8 == 82
        && OpCode::LOP_GETUDATAKS as u8 == 83
        && OpCode::LOP_CMPPROTO as u8 == 88
        && OpCode::LOP_FASTPCALL as u8 == 89
        && OpCode::LOP__COUNT as u8 == 90
);

impl OpCode {
    pub(crate) fn has_aux(self) -> bool {
        matches!(self, Self::LOP_GETGLOBAL
            | Self::LOP_SETGLOBAL
            | Self::LOP_GETIMPORT
            | Self::LOP_GETTABLEKS
            | Self::LOP_SETTABLEKS
            | Self::LOP_NAMECALL
            | Self::LOP_JUMPIFEQ
            | Self::LOP_JUMPIFLE
            | Self::LOP_JUMPIFLT
            | Self::LOP_JUMPIFNOTEQ
            | Self::LOP_JUMPIFNOTLE
            | Self::LOP_JUMPIFNOTLT
            | Self::LOP_NEWTABLE
            | Self::LOP_SETLIST
            | Self::LOP_FORGLOOP
            | Self::LOP_LOADKX
            | Self::LOP_FASTCALL2
            | Self::LOP_FASTCALL2K
            | Self::LOP_FASTCALL3
            | Self::LOP_JUMPXEQKNIL
            | Self::LOP_JUMPXEQKB
            | Self::LOP_JUMPXEQKN
            | Self::LOP_JUMPXEQKS
            | Self::LOP_GETUDATAKS
            | Self::LOP_SETUDATAKS
            | Self::LOP_NAMECALLUDATA
            | Self::LOP_NEWCLASSMEMBER
            | Self::LOP_CALLFB
            | Self::LOP_CMPPROTO)
    }
}
