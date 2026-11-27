//! Zero-dependency, `#![no_std]` S3-FIFO cache with SIMD-accelerated SwissTable
//! probing and `&self` reads.

#![no_std]
#![cfg_attr(feature = "pure-rust", forbid(unsafe_code))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod table;
pub mod weigher;

use alloc::vec::Vec;
use core::borrow::Borrow;
use core::fmt;
use core::hash::{BuildHasher, Hash, Hasher};
use core::iter::FusedIterator;
use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

use table::{GhostQueue, IndexTable};
pub use weigher::{UnitWeigher, Weigher};

const NONE: u32 = u32::MAX;
const MAX_FREQ: u8 = 3;

/// Default hash builder: `std::collections::hash_map::RandomState` when `std`
/// is enabled, or a deterministic 64-bit mixing `BuildHasher` in `no_std`.
#[cfg(feature = "std")]
pub type DefaultBuildHasher = std::collections::hash_map::RandomState;

/// Deterministic `no_std` fallback `BuildHasher` using FNV-1a + SplitMix64 finalizer.
#[cfg(not(feature = "std"))]
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultBuildHasher;

#[cfg(not(feature = "std"))]
#[derive(Clone)]
pub struct DefaultHasher(u64);

#[cfg(not(feature = "std"))]
impl Hasher for DefaultHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

#[cfg(not(feature = "std"))]
impl BuildHasher for DefaultBuildHasher {
    type Hasher = DefaultHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        DefaultHasher(0xcbf2_9ce4_8422_2325)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Queue {
    Small,
    Main,
}

struct Node<K, V> {
    key: K,
    value: V,
    hash: u64,
    weight: u64,
    freq: AtomicU8,
    queue: Queue,
    prev: u32,
    next: u32,
}

#[inline]
fn split_capacities(max_weight: u64) -> (u64, u64) {
    if max_weight == 0 {
        (0, 0)
    } else if max_weight == 1 {
        (1, 0)
    } else {
        let cap_s = (max_weight / 10).max(1);
        (cap_s, max_weight - cap_s)
    }
}

/// An S3-FIFO (Small / Main / Ghost) in-memory cache.
///
/// Reads via [`get`](Self::get) and [`peek`](Self::peek) only require `&self`
/// because per-entry frequency counters use relaxed [`AtomicU8`] operations.
pub struct S3Fifo<K, V, S = DefaultBuildHasher, W = UnitWeigher> {
    max_weight: u64,
    cap_s: u64,
    cap_m: u64,
    weight_s: u64,
    weight_m: u64,
    s_head: u32,
    s_tail: u32,
    s_len: usize,
    m_head: u32,
    m_tail: u32,
    m_len: usize,
    nodes: Vec<Option<Node<K, V>>>,
    free: Vec<u32>,
    table: IndexTable,
    ghost: GhostQueue,
    hash_builder: S,
    weigher: W,
}

impl<K, V> S3Fifo<K, V> {
    /// Creates an S3-FIFO cache with the given entry capacity using [`DefaultBuildHasher`].
    pub fn new(capacity: usize) -> S3Fifo<K, V> {
        Self::with_hasher(capacity, Default::default())
    }
}

impl<K, V, S: BuildHasher> S3Fifo<K, V, S, UnitWeigher> {
    /// Creates an S3-FIFO cache with the given entry capacity and custom hash builder.
    pub fn with_hasher(capacity: usize, hash_builder: S) -> Self {
        Self::with_weigher(capacity as u64, hash_builder, UnitWeigher)
    }
}

impl<K, V, S, W> S3Fifo<K, V, S, W> {
    /// Creates a weighted S3-FIFO cache with the given weight limit, hash builder, and weigher.
    pub fn with_weigher(max_weight: u64, hash_builder: S, weigher: W) -> Self {
        let (cap_s, cap_m) = split_capacities(max_weight);
        let cap_g = usize::try_from(cap_m).unwrap_or(usize::MAX);
        Self {
            max_weight,
            cap_s,
            cap_m,
            weight_s: 0,
            weight_m: 0,
            s_head: NONE,
            s_tail: NONE,
            s_len: 0,
            m_head: NONE,
            m_tail: NONE,
            m_len: 0,
            nodes: Vec::new(),
            free: Vec::new(),
            table: IndexTable::new(),
            ghost: GhostQueue::new(cap_g),
            hash_builder,
            weigher,
        }
    }

    /// Returns the number of entries currently stored in the cache.
    #[inline]
    pub fn len(&self) -> usize {
        self.s_len + self.m_len
    }

    /// Returns `true` if the cache contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the maximum capacity / weight budget of the cache.
    #[inline]
    pub fn capacity(&self) -> u64 {
        self.max_weight
    }

    /// Returns the total weight of all entries currently in the cache.
    #[inline]
    pub fn weight(&self) -> u64 {
        self.weight_s + self.weight_m
    }

    /// Removes all entries and clears the ghost queue.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free.clear();
        self.table.clear();
        self.ghost.clear();
        self.s_head = NONE;
        self.s_tail = NONE;
        self.s_len = 0;
        self.m_head = NONE;
        self.m_tail = NONE;
        self.m_len = 0;
        self.weight_s = 0;
        self.weight_m = 0;
    }

    /// Iterates over `(key, value)` pairs in the cache (Small FIFO then Main FIFO).
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            nodes: &self.nodes,
            cur: if self.s_head != NONE {
                self.s_head
            } else {
                self.m_head
            },
            in_small: self.s_head != NONE,
            m_head: self.m_head,
            remaining: self.len(),
        }
    }
}

impl<K, V, S, W> S3Fifo<K, V, S, W>
where
    S: BuildHasher,
{
    #[inline]
    fn hash_key<Q>(&self, key: &Q) -> u64
    where
        Q: Hash + ?Sized,
    {
        let mut state = self.hash_builder.build_hasher();
        key.hash(&mut state);
        state.finish()
    }

    #[inline]
    fn find_slot<Q>(&self, hash: u64, key: &Q) -> Option<u32>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.table.find(hash, |idx| {
            self.nodes[idx as usize]
                .as_ref()
                .is_some_and(|node| node.key.borrow() == key)
        })
    }

    /// Returns a reference to the value corresponding to `key` and increments its frequency.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let idx = self.find_slot(hash, key)?;
        let node = self.nodes[idx as usize].as_ref()?;
        let cur = node.freq.load(Relaxed);
        if cur < MAX_FREQ {
            node.freq.store(cur + 1, Relaxed);
        }
        Some(&node.value)
    }

    /// Returns a reference to the value corresponding to `key` without modifying frequency.
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let idx = self.find_slot(hash, key)?;
        self.nodes[idx as usize].as_ref().map(|n| &n.value)
    }

    /// Returns a mutable reference to the value corresponding to `key` and increments its frequency.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let idx = self.find_slot(hash, key)?;
        let node = self.nodes[idx as usize].as_mut()?;
        let cur = *node.freq.get_mut();
        if cur < MAX_FREQ {
            *node.freq.get_mut() = cur + 1;
        }
        Some(&mut node.value)
    }

    /// Returns `true` if the cache contains `key` without modifying frequency.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        self.find_slot(hash, key).is_some()
    }

    /// Removes `key` from the cache, returning the stored value if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let idx = self.table.remove(hash, |slot| {
            self.nodes[slot as usize]
                .as_ref()
                .is_some_and(|node| node.key.borrow() == key)
        })?;
        self.unlink(idx);
        let node = self.nodes[idx as usize].take()?;
        self.free.push(idx);
        Some(node.value)
    }
}

impl<K, V, S, W> S3Fifo<K, V, S, W>
where
    K: Hash + Eq,
    S: BuildHasher,
    W: Weigher<K, V>,
{
    /// Inserts `(key, value)` into the cache, returning the previous value if `key` existed.
    ///
    /// If the entry's weight exceeds `capacity()`, it is not cached (and any existing entry
    /// for `key` is removed and returned).
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = self.hash_key(&key);
        let new_weight = self.weigher.weight(&key, &value);

        if let Some(idx) = self.find_slot(hash, &key) {
            if self.max_weight == 0 || new_weight > self.max_weight {
                self.table.remove(hash, |slot| slot == idx);
                self.unlink(idx);
                let old = self.nodes[idx as usize].take()?;
                self.free.push(idx);
                return Some(old.value);
            }

            let old_value = {
                let node = self.nodes[idx as usize].as_mut()?;
                let old_weight = node.weight;
                node.weight = new_weight;
                let cur = *node.freq.get_mut();
                if cur < MAX_FREQ {
                    *node.freq.get_mut() = cur + 1;
                }
                let q = node.queue;
                let old_val = core::mem::replace(&mut node.value, value);
                match q {
                    Queue::Small => {
                        self.weight_s = self.weight_s - old_weight + new_weight;
                    }
                    Queue::Main => {
                        self.weight_m = self.weight_m - old_weight + new_weight;
                    }
                }
                old_val
            };

            self.evict_until_within_limit(0);
            return Some(old_value);
        }

        if self.max_weight == 0 || new_weight > self.max_weight {
            return None;
        }

        let _ = self.insert_new_entry(hash, key, value, new_weight);
        None
    }

    /// Returns a mutable reference to the value for `key`, inserting `f()` if absent.
    ///
    /// # Panics
    ///
    /// Panics if the cache has `capacity() == 0` or the inserted entry's weight exceeds `capacity()`.
    /// Use [`try_get_or_insert_with`](Self::try_get_or_insert_with) for a non-panicking variant.
    pub fn get_or_insert_with<F>(&mut self, key: K, f: F) -> &mut V
    where
        F: FnOnce() -> V,
    {
        self.try_get_or_insert_with(key, f)
            .expect("cannot insert into zero-capacity or weight-exceeded S3Fifo cache")
    }

    /// Returns a mutable reference to the value for `key`, inserting `f()` if absent.
    ///
    /// Returns `None` if `key` was absent and either `capacity() == 0` or the entry's weight
    /// exceeds `capacity()`.
    pub fn try_get_or_insert_with<F>(&mut self, key: K, f: F) -> Option<&mut V>
    where
        F: FnOnce() -> V,
    {
        let hash = self.hash_key(&key);
        let slot = if let Some(idx) = self.find_slot(hash, &key) {
            let node = self.nodes[idx as usize].as_mut()?;
            let cur = *node.freq.get_mut();
            if cur < MAX_FREQ {
                *node.freq.get_mut() = cur + 1;
            }
            idx
        } else {
            if self.max_weight == 0 {
                return None;
            }
            let value = f();
            let weight = self.weigher.weight(&key, &value);
            if weight > self.max_weight {
                return None;
            }
            self.insert_new_entry(hash, key, value, weight)
        };

        self.nodes[slot as usize].as_mut().map(|n| &mut n.value)
    }

    fn insert_new_entry(&mut self, hash: u64, key: K, value: V, weight: u64) -> u32 {
        let in_ghost = self.ghost.remove(hash);
        self.evict_until_within_limit(weight);

        let queue = if in_ghost && self.cap_m > 0 {
            Queue::Main
        } else {
            Queue::Small
        };

        let slot = self.alloc_node(Node {
            key,
            value,
            hash,
            weight,
            freq: AtomicU8::new(0),
            queue,
            prev: NONE,
            next: NONE,
        });
        self.push_head(queue, slot);
        self.table.insert_unique(hash, slot);
        slot
    }

    fn evict_until_within_limit(&mut self, incoming_weight: u64) {
        while (self.weight_s as u128) + (self.weight_m as u128) + (incoming_weight as u128)
            > self.max_weight as u128
        {
            if (self.weight_s > self.cap_s || self.m_len == 0) && self.s_len > 0 {
                self.evict_s();
            } else if self.m_len > 0 {
                self.evict_m();
            } else {
                break;
            }
        }
    }

    fn evict_s(&mut self) {
        let Some(idx) = self.pop_tail(Queue::Small) else {
            return;
        };
        let freq = *self.nodes[idx as usize]
            .as_mut()
            .expect("valid S tail")
            .freq
            .get_mut();

        if freq > 0 && self.cap_m > 0 {
            *self.nodes[idx as usize]
                .as_mut()
                .expect("valid promoted node")
                .freq
                .get_mut() = 0;
            self.push_head(Queue::Main, idx);
            while self.weight_m > self.cap_m && self.m_len > 0 {
                self.evict_m();
            }
        } else {
            let node = self.nodes[idx as usize].take().expect("valid S tail");
            self.table.remove(node.hash, |slot| slot == idx);
            self.ghost.push(node.hash);
            self.free.push(idx);
        }
    }

    fn evict_m(&mut self) {
        while let Some(idx) = self.pop_tail(Queue::Main) {
            let freq = *self.nodes[idx as usize]
                .as_mut()
                .expect("valid M tail")
                .freq
                .get_mut();
            if freq > 0 {
                *self.nodes[idx as usize]
                    .as_mut()
                    .expect("valid M tail")
                    .freq
                    .get_mut() = freq - 1;
                self.push_head(Queue::Main, idx);
            } else {
                let node = self.nodes[idx as usize].take().expect("valid M tail");
                self.table.remove(node.hash, |slot| slot == idx);
                self.free.push(idx);
                return;
            }
        }
    }
}

impl<K, V, S, W> S3Fifo<K, V, S, W> {
    #[inline]
    fn alloc_node(&mut self, node: Node<K, V>) -> u32 {
        if let Some(idx) = self.free.pop() {
            self.nodes[idx as usize] = Some(node);
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(Some(node));
            idx
        }
    }

    #[inline]
    fn push_head(&mut self, queue: Queue, idx: u32) {
        let weight = {
            let node = self.nodes[idx as usize].as_mut().expect("valid node");
            node.queue = queue;
            node.prev = NONE;
            node.weight
        };

        match queue {
            Queue::Small => {
                let old_head = self.s_head;
                self.nodes[idx as usize].as_mut().unwrap().next = old_head;
                if old_head != NONE {
                    self.nodes[old_head as usize].as_mut().unwrap().prev = idx;
                } else {
                    self.s_tail = idx;
                }
                self.s_head = idx;
                self.s_len += 1;
                self.weight_s += weight;
            }
            Queue::Main => {
                let old_head = self.m_head;
                self.nodes[idx as usize].as_mut().unwrap().next = old_head;
                if old_head != NONE {
                    self.nodes[old_head as usize].as_mut().unwrap().prev = idx;
                } else {
                    self.m_tail = idx;
                }
                self.m_head = idx;
                self.m_len += 1;
                self.weight_m += weight;
            }
        }
    }

    #[inline]
    fn pop_tail(&mut self, queue: Queue) -> Option<u32> {
        let tail = match queue {
            Queue::Small => self.s_tail,
            Queue::Main => self.m_tail,
        };
        if tail == NONE {
            return None;
        }
        self.unlink(tail);
        Some(tail)
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let (queue, prev, next, weight) = {
            let node = self.nodes[idx as usize].as_mut().expect("valid node");
            let info = (node.queue, node.prev, node.next, node.weight);
            node.prev = NONE;
            node.next = NONE;
            info
        };

        match queue {
            Queue::Small => {
                if prev != NONE {
                    self.nodes[prev as usize].as_mut().unwrap().next = next;
                } else {
                    self.s_head = next;
                }
                if next != NONE {
                    self.nodes[next as usize].as_mut().unwrap().prev = prev;
                } else {
                    self.s_tail = prev;
                }
                self.s_len -= 1;
                self.weight_s -= weight;
            }
            Queue::Main => {
                if prev != NONE {
                    self.nodes[prev as usize].as_mut().unwrap().next = next;
                } else {
                    self.m_head = next;
                }
                if next != NONE {
                    self.nodes[next as usize].as_mut().unwrap().prev = prev;
                } else {
                    self.m_tail = prev;
                }
                self.m_len -= 1;
                self.weight_m -= weight;
            }
        }
    }
}

/// Iterator over `(&K, &V)` pairs in an [`S3Fifo`] cache.
pub struct Iter<'a, K, V> {
    nodes: &'a [Option<Node<K, V>>],
    cur: u32,
    in_small: bool,
    m_head: u32,
    remaining: usize,
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == NONE {
            if self.in_small {
                self.in_small = false;
                self.cur = self.m_head;
            }
            if self.cur == NONE {
                return None;
            }
        }

        let node = self.nodes[self.cur as usize].as_ref()?;
        self.cur = node.next;
        if self.cur == NONE && self.in_small {
            self.in_small = false;
            self.cur = self.m_head;
        }
        self.remaining -= 1;
        Some((&node.key, &node.value))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K, V> FusedIterator for Iter<'_, K, V> {}

impl<'a, K, V, S, W> IntoIterator for &'a S3Fifo<K, V, S, W> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<K, V, S, W> fmt::Debug for S3Fifo<K, V, S, W>
where
    K: fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3Fifo")
            .field("len", &self.len())
            .field("capacity", &self.max_weight)
            .field("weight", &self.weight())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    struct LenWeigher;
    impl Weigher<String, String> for LenWeigher {
        fn weight(&self, key: &String, value: &String) -> u64 {
            (key.len() + value.len()) as u64
        }
    }

    #[test]
    fn sync_and_send_bounds() {
        fn assert_sync<T: Sync>() {}
        fn assert_send<T: Send>() {}
        assert_sync::<S3Fifo<String, Vec<u8>>>();
        assert_send::<S3Fifo<String, Vec<u8>>>();
    }

    #[test]
    fn zero_and_one_capacity() {
        let mut c0 = S3Fifo::new(0);
        assert_eq!(c0.insert("a", 1), None);
        assert_eq!(c0.len(), 0);
        assert_eq!(c0.get("a"), None);
        assert_eq!(c0.try_get_or_insert_with("a", || 1), None);

        let mut c1 = S3Fifo::new(1);
        assert_eq!(c1.insert("a", 1), None);
        assert_eq!(c1.get("a"), Some(&1));
        assert_eq!(c1.insert("b", 2), None);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1.get("a"), None);
        assert_eq!(c1.get("b"), Some(&2));
    }

    #[test]
    fn promotion_ghost_and_eviction() {
        // cap=10 -> cap_s=1, cap_m=9, cap_g=9
        let mut cache = S3Fifo::new(10);
        for i in 0..10 {
            cache.insert(i, i * 10);
        }
        // Hit key 0 in Small so it gets promoted to Main on eviction
        assert_eq!(cache.get(&0), Some(&0));
        // Insert key 10 -> triggers evict_s on key 0 (promoted to M), then key 1 (dropped to Ghost)
        cache.insert(10, 100);
        assert_eq!(cache.len(), 10);
        assert_eq!(cache.peek(&0), Some(&0));
        assert_eq!(cache.peek(&1), None);

        // Re-inserting ghost key 1 should place it into Main
        cache.insert(1, 10);
        assert_eq!(cache.peek(&1), Some(&10));
    }

    #[test]
    fn updates_remove_and_iter() {
        let mut cache = S3Fifo::new(4);
        assert_eq!(cache.insert("k1", 1), None);
        assert_eq!(cache.insert("k1", 2), Some(1));
        assert_eq!(cache.get("k1"), Some(&2));
        *cache.get_mut("k1").unwrap() = 3;
        assert_eq!(cache.peek("k1"), Some(&3));
        assert!(cache.contains_key("k1"));
        assert_eq!(cache.iter().count(), 1);
        assert_eq!(cache.remove("k1"), Some(3));
        assert!(cache.is_empty());
        assert_eq!(cache.get_or_insert_with("k2", || 42), &mut 42);
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn weighted_eviction_and_oversized_rejection() {
        let mut cache =
            S3Fifo::with_weigher(10, <DefaultBuildHasher as Default>::default(), LenWeigher);
        // Weight 11 > 10 -> rejected cleanly
        assert_eq!(cache.insert(String::from("123456"), String::from("12345")), None);
        assert!(cache.is_empty());

        assert_eq!(cache.insert(String::from("aa"), String::from("bbb")), None); // w=5
        assert_eq!(cache.weight(), 5);
        assert_eq!(cache.insert(String::from("cc"), String::from("ddd")), None); // w=5
        assert_eq!(cache.weight(), 10);
        assert_eq!(cache.insert(String::from("ee"), String::from("ffffff")), None); // w=8 -> evicts both
        assert!(cache.weight() <= 10);
        assert_eq!(cache.peek(&String::from("ee")), Some(&String::from("ffffff")));
    }
}
