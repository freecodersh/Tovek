use std::ops::Range;

use rustc_hash::FxHashMap;

use crate::RcLocal;

const SEGMENT: u64 = 1 << 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    Lifted(u32),
    Minted(u32),
    Other(u32),
}

#[derive(Clone, Debug, Default)]
pub struct LocalIndex {
    lifted: Range<u64>,
    minted: u64,
    others: FxHashMap<u64, u32>,
}

impl LocalIndex {
    /// `lifted` are the ids minted while lifting the function; `minted` is the
    /// first id of its segment.
    pub fn new(lifted: Range<u64>, minted: u64) -> Self {
        Self { lifted, minted, others: FxHashMap::default() }
    }

    fn classify(&self, id: u64) -> Option<Slot> {
        if self.lifted.contains(&id) {
            Some(Slot::Lifted((id - self.lifted.start) as u32))
        } else if id.wrapping_sub(self.minted) < SEGMENT {
            Some(Slot::Minted((id - self.minted) as u32))
        } else {
            self.others.get(&id).map(|&index| Slot::Other(index))
        }
    }

    #[inline]
    pub fn slot(&mut self, local: &RcLocal) -> Slot {
        let id = local.stable_id();
        if let Some(slot) = self.classify(id) {
            return slot;
        }
        let next = self.others.len() as u32;
        self.others.insert(id, next);
        Slot::Other(next)
    }

    #[inline]
    pub fn find(&self, local: &RcLocal) -> Option<Slot> {
        self.classify(local.stable_id())
    }
}

#[derive(Clone, Debug, Default)]
pub struct LocalVec<T> {
    lifted: Vec<T>,
    minted: Vec<T>,
    others: Vec<T>,
    fill: T,
}

impl<T: Clone> LocalVec<T> {
    pub fn new(fill: T) -> Self {
        Self { lifted: Vec::new(), minted: Vec::new(), others: Vec::new(), fill }
    }

    pub fn of_minted(minted: Vec<T>) -> Self where T: Default {
        Self { minted, ..Self::new(T::default()) }
    }

    fn part(&self, slot: Slot) -> (&Vec<T>, usize) {
        match slot {
            Slot::Lifted(index) => (&self.lifted, index as usize),
            Slot::Minted(index) => (&self.minted, index as usize),
            Slot::Other(index) => (&self.others, index as usize),
        }
    }

    #[inline]
    pub fn get(&self, slot: Slot) -> &T {
        let (values, index) = self.part(slot);
        values.get(index).unwrap_or(&self.fill)
    }

    #[inline]
    pub fn get_mut(&mut self, slot: Slot) -> &mut T {
        let (values, index) = match slot {
            Slot::Lifted(index) => (&mut self.lifted, index as usize),
            Slot::Minted(index) => (&mut self.minted, index as usize),
            Slot::Other(index) => (&mut self.others, index as usize),
        };
        if index >= values.len() {
            values.resize(index + 1, self.fill.clone());
        }
        &mut values[index]
    }

    pub fn minted_mut(&mut self) -> &mut [T] {
        &mut self.minted
    }

    /// Every stored value, in slot order (lifted, minted, others).
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.lifted.iter().chain(&self.minted).chain(&self.others)
    }
}
