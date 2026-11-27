//! Compact, SwissTable-style open-addressed index table and $O(1)$ ghost queue.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(target_arch = "x86_64", not(feature = "pure-rust")))]
mod x86;

#[cfg(all(target_arch = "aarch64", not(feature = "pure-rust")))]
mod aarch64;

#[allow(dead_code)]
mod scalar;

/// Control byte representing an empty bucket.
pub(crate) const EMPTY: u8 = 0x80;
/// Control byte representing a deleted tombstone bucket.
pub(crate) const DELETED: u8 = 0xFE;
/// Number of control bytes probed per group.
pub(crate) const GROUP_WIDTH: usize = 16;

const NONE: u32 = u32::MAX;

#[inline]
fn h2(hash: u64) -> u8 {
    ((hash >> 57) as u8) & 0x7F
}

#[inline]
fn group_match_byte(group: &[u8; GROUP_WIDTH], byte: u8) -> u16 {
    #[cfg(all(target_arch = "x86_64", not(feature = "pure-rust")))]
    {
        x86::match_byte(group, byte)
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "pure-rust")))]
    {
        aarch64::match_byte(group, byte)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(feature = "pure-rust")),
        all(target_arch = "aarch64", not(feature = "pure-rust"))
    )))]
    {
        scalar::match_byte(group, byte)
    }
}

#[inline]
fn group_match_empty(group: &[u8; GROUP_WIDTH]) -> u16 {
    #[cfg(all(target_arch = "x86_64", not(feature = "pure-rust")))]
    {
        x86::match_empty(group)
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "pure-rust")))]
    {
        aarch64::match_empty(group)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(feature = "pure-rust")),
        all(target_arch = "aarch64", not(feature = "pure-rust"))
    )))]
    {
        scalar::match_empty(group)
    }
}

#[inline]
fn group_match_empty_or_deleted(group: &[u8; GROUP_WIDTH]) -> u16 {
    #[cfg(all(target_arch = "x86_64", not(feature = "pure-rust")))]
    {
        x86::match_empty_or_deleted(group)
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "pure-rust")))]
    {
        aarch64::match_empty_or_deleted(group)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", not(feature = "pure-rust")),
        all(target_arch = "aarch64", not(feature = "pure-rust"))
    )))]
    {
        scalar::match_empty_or_deleted(group)
    }
}

#[inline]
fn max_load(num_buckets: usize) -> usize {
    // 7/8 load factor; guarantees at least 2 EMPTY slots when num_buckets >= 16.
    (num_buckets * 7) / 8
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn buckets_for_capacity(cap: usize) -> usize {
    if cap == 0 {
        return 0;
    }
    // Find smallest power of two >= GROUP_WIDTH such that (n * 7) / 8 >= cap.
    let needed = (cap.saturating_mul(8) - 1) / 7 + 1;
    needed.max(GROUP_WIDTH).next_power_of_two()
}

/// SwissTable-style open-addressed table mapping `(hash, eq)` to a `u32` slot index.
pub(crate) struct IndexTable {
    /// Control bytes with `GROUP_WIDTH` mirror padding at the end.
    ctrl: Vec<u8>,
    /// Bucket payload `(hash, slot_index)`.
    buckets: Vec<(u64, u32)>,
    /// `num_buckets - 1` when allocated, `0` when empty/unallocated.
    bucket_mask: usize,
    /// Number of occupied (`FULL`) entries.
    len: usize,
    /// Number of `EMPTY` slots remaining before reaching 7/8 load factor.
    growth_left: usize,
}

impl IndexTable {
    pub(crate) fn new() -> Self {
        Self {
            ctrl: Vec::new(),
            buckets: Vec::new(),
            bucket_mask: 0,
            len: 0,
            growth_left: 0,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let num_buckets = buckets_for_capacity(cap);
        if num_buckets == 0 {
            return Self::new();
        }
        Self {
            ctrl: vec![EMPTY; num_buckets + GROUP_WIDTH],
            buckets: vec![(0, 0); num_buckets],
            bucket_mask: num_buckets - 1,
            len: 0,
            growth_left: max_load(num_buckets),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn clear(&mut self) {
        if self.buckets.is_empty() {
            return;
        }
        self.ctrl.fill(EMPTY);
        self.len = 0;
        self.growth_left = max_load(self.buckets.len());
    }

    #[inline]
    fn load_group(&self, pos: usize) -> &[u8; GROUP_WIDTH] {
        // `ctrl` has `GROUP_WIDTH` mirror bytes at the end, so `pos..pos + GROUP_WIDTH`
        // is always in bounds for `pos < buckets.len()`.
        self.ctrl[pos..pos + GROUP_WIDTH]
            .try_into()
            .expect("group slice length matches GROUP_WIDTH")
    }

    #[inline]
    fn set_ctrl(&mut self, idx: usize, val: u8) {
        self.ctrl[idx] = val;
        if idx < GROUP_WIDTH {
            self.ctrl[idx + self.bucket_mask + 1] = val;
        }
    }

    /// Finds the `u32` index matching `hash` and `eq`.
    pub(crate) fn find(&self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let tag = h2(hash);
        let mut pos = (hash as usize) & self.bucket_mask;
        let mut stride = 0usize;

        loop {
            let group = self.load_group(pos);
            let mut matches = group_match_byte(group, tag);
            while matches != 0 {
                let bit = matches.trailing_zeros() as usize;
                let slot = (pos + bit) & self.bucket_mask;
                let (b_hash, b_idx) = self.buckets[slot];
                if b_hash == hash && eq(b_idx) {
                    return Some(b_idx);
                }
                matches &= matches - 1;
            }
            if group_match_empty(group) != 0 {
                return None;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & self.bucket_mask;
        }
    }

    /// Inserts `(hash, index)` assuming the key is not already present in the table.
    pub(crate) fn insert_unique(&mut self, hash: u64, index: u32) {
        if self.growth_left == 0 {
            self.rehash_or_grow();
        }
        let slot = self.find_insert_slot(hash);
        let was_empty = self.ctrl[slot] == EMPTY;
        self.set_ctrl(slot, h2(hash));
        self.buckets[slot] = (hash, index);
        self.len += 1;
        if was_empty {
            self.growth_left -= 1;
        }
    }

    /// Removes the entry matching `hash` and `eq`, returning its `u32` index if found.
    pub(crate) fn remove(&mut self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let tag = h2(hash);
        let mut pos = (hash as usize) & self.bucket_mask;
        let mut stride = 0usize;

        loop {
            let group = self.load_group(pos);
            let mut matches = group_match_byte(group, tag);
            while matches != 0 {
                let bit = matches.trailing_zeros() as usize;
                let slot = (pos + bit) & self.bucket_mask;
                let (b_hash, b_idx) = self.buckets[slot];
                if b_hash == hash && eq(b_idx) {
                    self.erase_slot(slot);
                    return Some(b_idx);
                }
                matches &= matches - 1;
            }
            if group_match_empty(group) != 0 {
                return None;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & self.bucket_mask;
        }
    }

    #[inline]
    fn erase_slot(&mut self, slot: usize) {
        self.len -= 1;
        let before_start = slot.wrapping_sub(GROUP_WIDTH) & self.bucket_mask;
        let empty_before = group_match_empty(self.load_group(before_start)).leading_zeros();
        let empty_after = group_match_empty(self.load_group(slot)).trailing_zeros();

        if empty_before + empty_after < GROUP_WIDTH as u32 {
            self.set_ctrl(slot, EMPTY);
            self.growth_left += 1;
        } else {
            self.set_ctrl(slot, DELETED);
        }
    }

    fn find_insert_slot(&self, hash: u64) -> usize {
        let mut pos = (hash as usize) & self.bucket_mask;
        let mut stride = 0usize;

        loop {
            let group = self.load_group(pos);
            let avail = group_match_empty_or_deleted(group);
            if avail != 0 {
                let bit = avail.trailing_zeros() as usize;
                return (pos + bit) & self.bucket_mask;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & self.bucket_mask;
        }
    }

    fn rehash_or_grow(&mut self) {
        let old_buckets = self.buckets.len();
        let new_buckets = if old_buckets == 0 {
            GROUP_WIDTH
        } else if self.len <= (old_buckets * 5) / 8 {
            // Rehash in place when tombstones account for significant load.
            old_buckets
        } else {
            old_buckets * 2
        };
        self.rehash(new_buckets);
    }

    fn rehash(&mut self, new_buckets: usize) {
        let old_ctrl = core::mem::replace(&mut self.ctrl, vec![EMPTY; new_buckets + GROUP_WIDTH]);
        let old_buckets = core::mem::replace(&mut self.buckets, vec![(0, 0); new_buckets]);
        self.bucket_mask = new_buckets - 1;
        self.growth_left = max_load(new_buckets) - self.len;

        for (idx, &ctrl) in old_ctrl.iter().take(old_buckets.len()).enumerate() {
            if (ctrl & 0x80) == 0 {
                let (hash, slot_idx) = old_buckets[idx];
                let dst = self.find_insert_slot_empty_only(hash);
                self.set_ctrl(dst, ctrl);
                self.buckets[dst] = (hash, slot_idx);
            }
        }
    }

    #[inline]
    fn find_insert_slot_empty_only(&self, hash: u64) -> usize {
        let mut pos = (hash as usize) & self.bucket_mask;
        let mut stride = 0usize;

        loop {
            let group = self.load_group(pos);
            let avail = group_match_empty(group);
            if avail != 0 {
                let bit = avail.trailing_zeros() as usize;
                return (pos + bit) & self.bucket_mask;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & self.bucket_mask;
        }
    }
}

#[derive(Clone, Copy)]
struct GhostSlot {
    hash: u64,
    prev: u32,
    next: u32,
}

/// Compact $O(1)$ FIFO ghost queue tracking evicted `u64` key hashes.
pub(crate) struct GhostQueue {
    cap: usize,
    slots: Vec<GhostSlot>,
    head: u32,
    tail: u32,
    free_head: u32,
    len: usize,
    table: IndexTable,
}

impl GhostQueue {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            slots: Vec::new(),
            head: NONE,
            tail: NONE,
            free_head: NONE,
            len: 0,
            table: IndexTable::new(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.head = NONE;
        self.tail = NONE;
        self.free_head = NONE;
        self.len = 0;
        self.table.clear();
    }

    #[inline]
    pub(crate) fn contains(&self, hash: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        self.table
            .find(hash, |idx| self.slots[idx as usize].hash == hash)
            .is_some()
    }

    /// Inserts `hash` into the ghost queue, evicting the oldest entry if full.
    pub(crate) fn push(&mut self, hash: u64) {
        if self.cap == 0 {
            return;
        }
        if self.contains(hash) {
            return;
        }

        let slot = if self.len == self.cap {
            let old_slot = self.pop_tail_slot();
            let old_hash = self.slots[old_slot as usize].hash;
            self.table.remove(old_hash, |idx| idx == old_slot);
            old_slot
        } else {
            self.alloc_slot()
        };

        self.slots[slot as usize].hash = hash;
        self.push_head_slot(slot);
        self.table.insert_unique(hash, slot);
    }

    /// Removes `hash` from the ghost queue if present, returning `true` if found.
    pub(crate) fn remove(&mut self, hash: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        if let Some(slot) = self
            .table
            .remove(hash, |idx| self.slots[idx as usize].hash == hash)
        {
            self.unlink_slot(slot);
            self.free_slot(slot);
            true
        } else {
            false
        }
    }

    #[inline]
    fn alloc_slot(&mut self) -> u32 {
        if self.free_head != NONE {
            let slot = self.free_head;
            self.free_head = self.slots[slot as usize].next;
            slot
        } else {
            let slot = self.slots.len() as u32;
            self.slots.push(GhostSlot {
                hash: 0,
                prev: NONE,
                next: NONE,
            });
            slot
        }
    }

    #[inline]
    fn free_slot(&mut self, slot: u32) {
        self.slots[slot as usize].prev = NONE;
        self.slots[slot as usize].next = self.free_head;
        self.free_head = slot;
    }

    #[inline]
    fn push_head_slot(&mut self, slot: u32) {
        let old_head = self.head;
        self.slots[slot as usize].prev = NONE;
        self.slots[slot as usize].next = old_head;
        if old_head != NONE {
            self.slots[old_head as usize].prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
        self.len += 1;
    }

    #[inline]
    fn pop_tail_slot(&mut self) -> u32 {
        let slot = self.tail;
        self.unlink_slot(slot);
        slot
    }

    #[inline]
    fn unlink_slot(&mut self, slot: u32) {
        let prev = self.slots[slot as usize].prev;
        let next = self.slots[slot as usize].next;
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[slot as usize].prev = NONE;
        self.slots[slot as usize].next = NONE;
        self.len -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_table_insert_find_remove_rehash() {
        let mut t = IndexTable::new();
        assert_eq!(t.find(123, |_| true), None);

        for i in 0..200u32 {
            let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            t.insert_unique(h, i);
        }
        assert_eq!(t.len(), 200);

        for i in 0..200u32 {
            let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            assert_eq!(t.find(h, |idx| idx == i), Some(i));
        }

        // Remove half and verify remaining
        for i in (0..200u32).step_by(2) {
            let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            assert_eq!(t.remove(h, |idx| idx == i), Some(i));
            assert_eq!(t.remove(h, |idx| idx == i), None);
        }
        assert_eq!(t.len(), 100);

        for i in 0..200u32 {
            let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let expected = if i % 2 == 1 { Some(i) } else { None };
            assert_eq!(t.find(h, |idx| idx == i), expected);
        }

        t.clear();
        assert_eq!(t.len(), 0);
        assert_eq!(t.find(0, |_| true), None);
    }

    #[test]
    fn index_table_hash_collisions() {
        let mut t = IndexTable::with_capacity(4);
        let h = 0x1234_5678_9abc_def0u64;
        for i in 0..50u32 {
            t.insert_unique(h, i);
        }
        assert_eq!(t.len(), 50);
        for i in 0..50u32 {
            assert_eq!(t.find(h, |idx| idx == i), Some(i));
        }
        assert_eq!(t.remove(h, |idx| idx == 25), Some(25));
        assert_eq!(t.find(h, |idx| idx == 25), None);
        assert_eq!(t.find(h, |idx| idx == 26), Some(26));
    }

    #[test]
    fn ghost_queue_fifo_and_middle_remove() {
        let mut g = GhostQueue::new(3);
        assert_eq!(g.capacity(), 3);
        g.push(1);
        g.push(2);
        g.push(3);
        assert_eq!(g.len(), 3);
        assert!(g.contains(1));
        assert!(g.remove(2));
        assert!(!g.contains(2));
        assert_eq!(g.len(), 2);

        g.push(4);
        assert_eq!(g.len(), 3);
        // Queue order oldest->newest is 1, 3, 4; pushing 5 should evict 1.
        g.push(5);
        assert!(!g.contains(1));
        assert!(g.contains(3));
        assert!(g.contains(4));
        assert!(g.contains(5));
    }
}
