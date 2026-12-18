//! Compact generational slot pool backed by a flat `Vec` (zero hashing, O(1) lookup).
//!
//! Handles pack a 20-bit slot index (1-based; `0` is invalid) in the low bits and a
//! 12-bit non-zero generation counter in the high bits.

const INDEX_BITS: u32 = 20;
const INDEX_MASK: u32 = (1 << INDEX_BITS) - 1;
const GEN_MASK: u32 = (1 << (32 - INDEX_BITS)) - 1;

#[inline]
pub fn pack_handle(index: usize, generation: u32) -> u32 {
    debug_assert!(index < (INDEX_MASK as usize));
    ((generation & GEN_MASK) << INDEX_BITS) | (((index as u32) + 1) & INDEX_MASK)
}

#[inline]
pub fn unpack_handle(raw: u32) -> Option<(usize, u32)> {
    let idx1 = raw & INDEX_MASK;
    if idx1 == 0 {
        return None;
    }
    let gen = (raw >> INDEX_BITS) & GEN_MASK;
    Some(((idx1 - 1) as usize, gen))
}

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

pub struct SlotPool<T> {
    slots: Vec<Slot<T>>,
    free: Vec<usize>,
}

impl<T> Default for SlotPool<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl<T> SlotPool<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub fn insert(&mut self, value: T) -> u32 {
        if let Some(idx) = self.free.pop() {
            let slot = &mut self.slots[idx];
            slot.value = Some(value);
            return pack_handle(idx, slot.generation);
        }
        let idx = self.slots.len();
        assert!(
            idx < (INDEX_MASK as usize),
            "game-kit-gfx resource pool overflow"
        );
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        pack_handle(idx, 1)
    }

    #[inline]
    pub fn get(&self, raw: u32) -> Option<&T> {
        let (idx, gen) = unpack_handle(raw)?;
        let slot = self.slots.get(idx)?;
        if slot.generation == gen {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, raw: u32) -> Option<&mut T> {
        let (idx, gen) = unpack_handle(raw)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation == gen {
            slot.value.as_mut()
        } else {
            None
        }
    }

    pub fn remove(&mut self, raw: u32) -> Option<T> {
        let (idx, gen) = unpack_handle(raw)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != gen {
            return None;
        }
        let val = slot.value.take()?;
        let mut next_gen = slot.generation.wrapping_add(1) & GEN_MASK;
        if next_gen == 0 {
            next_gen = 1;
        }
        slot.generation = next_gen;
        self.free.push(idx);
        Some(val)
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.slots.len());
        for slot in &mut self.slots {
            if let Some(v) = slot.value.take() {
                out.push(v);
            }
        }
        self.slots.clear();
        self.free.clear();
        out
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots.iter_mut().filter_map(|s| s.value.as_mut())
    }
}
