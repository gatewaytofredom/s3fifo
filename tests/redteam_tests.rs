use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, RwLock,
};
use std::thread;

use s3fifo::{S3Fifo, Weigher};

/// Deterministic SplitMix64 PRNG for reproducible tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }
}

/// Custom BuildHasher that ALWAYS returns hash 0 (100% collision).
#[derive(Clone, Copy, Default)]
struct ZeroBuildHasher;

#[derive(Default)]
struct ZeroHasher;

impl Hasher for ZeroHasher {
    fn finish(&self) -> u64 {
        0
    }

    fn write(&mut self, _bytes: &[u8]) {}
}

impl BuildHasher for ZeroBuildHasher {
    type Hasher = ZeroHasher;

    fn build_hasher(&self) -> Self::Hasher {
        ZeroHasher
    }
}

#[derive(Clone, Copy, Default)]
struct TupleWeigher;

impl<K> Weigher<K, (usize, u64)> for TupleWeigher {
    fn weight(&self, _key: &K, value: &(usize, u64)) -> u64 {
        value.1
    }
}

#[test]
fn capacity_edge_cases() {
    let caps = [0usize, 1, 2, 3, 9, 10, 11, 100, 10_000];
    for &cap in &caps {
        let mut cache = S3Fifo::new(cap);
        assert_eq!(cache.capacity(), cap as u64);
        assert!(cache.is_empty());

        let ops = (cap * 3).clamp(25, 25_000);
        for i in 0..ops {
            let key = i % (cap.max(1) * 2);
            let _ = cache.insert(key, key * 10);
            assert!(cache.len() <= cap);
            assert_eq!(cache.weight(), cache.len() as u64);

            if cap == 0 {
                assert!(cache.is_empty());
                assert_eq!(cache.get(&key), None);
                assert_eq!(cache.peek(&key), None);
                assert_eq!(cache.get_mut(&key), None);
                assert_eq!(cache.try_get_or_insert_with(key, || 1), None);
                assert_eq!(cache.remove(&key), None);
            } else {
                // Newly inserted item must be present immediately.
                assert_eq!(cache.peek(&key), Some(&(key * 10)));
                assert_eq!(cache.get(&key), Some(&(key * 10)));
                assert!(cache.contains_key(&key));
            }
        }

        assert_eq!(cache.iter().count(), cache.len());
        assert!(cache.len() <= cap);

        // Remove half of the currently present keys.
        let present: Vec<usize> = cache.iter().map(|(&k, _)| k).collect();
        for (idx, k) in present.iter().enumerate() {
            if idx % 2 == 0 {
                let removed = cache.remove(k);
                assert_eq!(removed, Some(k * 10));
                assert_eq!(cache.peek(k), None);
            }
        }
        assert_eq!(cache.iter().count(), cache.len());
        assert!(cache.len() <= cap);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.weight(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.iter().count(), 0);
    }
}

#[test]
fn hash_collision_torture_zero_hash() {
    // Part 1: All 500 keys live simultaneously in the cache (forces IndexTable grows & probing under 100% collision).
    let mut cache = S3Fifo::with_hasher(600, ZeroBuildHasher);
    for i in 0..500usize {
        assert_eq!(cache.insert(i, i * 3), None);
    }
    assert_eq!(cache.len(), 500);
    for i in 0..500usize {
        assert_eq!(cache.get(&i), Some(&(i * 3)));
    }

    // Update every 3rd key, remove every 5th key.
    let mut expected: HashMap<usize, usize> = (0..500).map(|i| (i, i * 3)).collect();
    for i in (0..500usize).step_by(3) {
        let new_val = i * 7 + 1;
        assert_eq!(cache.insert(i, new_val), expected.insert(i, new_val));
    }
    for i in (0..500usize).step_by(5) {
        assert_eq!(cache.remove(&i), expected.remove(&i));
        assert_eq!(cache.remove(&i), None);
    }
    assert_eq!(cache.len(), expected.len());

    // Re-insert removed keys + 200 new keys (triggers rehash_or_grow / tombstone cleanup).
    for i in 0..700usize {
        if cache.len() == 600 && !expected.contains_key(&i) {
            break;
        }
        let val = i * 11 + 5;
        assert_eq!(cache.insert(i, val), expected.insert(i, val));
    }
    assert_eq!(cache.len(), expected.len());
    for (&k, &v) in &expected {
        assert_eq!(cache.peek(&k), Some(&v));
        assert_eq!(cache.get(&k), Some(&v));
    }
    assert_eq!(cache.iter().count(), expected.len());

    // Part 2: 500-key collision stream through a smaller capacity=64 cache (exercises GhostQueue + eviction under total collision).
    let mut small = S3Fifo::with_hasher(64, ZeroBuildHasher);
    for i in 0..500usize {
        let _ = small.insert(i, i + 1000);
        assert!(small.len() <= 64);
        assert_eq!(small.peek(&i), Some(&(i + 1000)));
    }
    let collected: Vec<(usize, usize)> = small.iter().map(|(&k, &v)| (k, v)).collect();
    assert_eq!(collected.len(), small.len());
    for (k, v) in collected {
        assert_eq!(v, k + 1000);
        assert_eq!(small.get(&k), Some(&(k + 1000)));
    }
}

#[test]
fn weighted_eviction_torture() {
    // 1. Zero-weight items
    let mut c_zero = S3Fifo::with_weigher(10, ZeroBuildHasher, TupleWeigher);
    for i in 0..50usize {
        assert_eq!(c_zero.insert(i, (i, 0)), None);
        assert_eq!(c_zero.weight(), 0);
    }
    assert_eq!(c_zero.len(), 50);
    for i in 0..50usize {
        assert_eq!(c_zero.peek(&i), Some(&(i, 0)));
    }

    // 2. Oversized rejection without evicting existing entries
    let mut cache = S3Fifo::with_weigher(100, ZeroBuildHasher, TupleWeigher);
    assert_eq!(cache.insert("k1", (1, 40)), None);
    assert_eq!(cache.insert("k2", (2, 60)), None);
    assert_eq!(cache.weight(), 100);
    assert_eq!(cache.len(), 2);

    // Oversized item (weight 101 > 100) must be rejected cleanly without evicting k1 or k2.
    assert_eq!(cache.insert("huge", (999, 101)), None);
    assert_eq!(cache.weight(), 100);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.peek(&"k1"), Some(&(1, 40)));
    assert_eq!(cache.peek(&"k2"), Some(&(2, 60)));
    assert_eq!(cache.peek(&"huge"), None);

    // try_get_or_insert_with with oversized item must also return None without evicting.
    assert_eq!(cache.try_get_or_insert_with("huge2", || (888, 150)), None);
    assert_eq!(cache.weight(), 100);
    assert_eq!(cache.len(), 2);

    // 3. Updating existing key to larger weight <= max_weight triggers eviction of other keys.
    assert_eq!(cache.insert("k1", (10, 80)), Some((1, 40)));
    assert!(cache.weight() <= 100);
    assert_eq!(cache.peek(&"k1"), Some(&(10, 80)));
    assert_eq!(cache.peek(&"k2"), None);
    assert_eq!(cache.weight(), 80);

    // 4. Updating existing key to weight > max_weight removes it and returns old value.
    assert_eq!(cache.insert("k1", (11, 101)), Some((10, 80)));
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.weight(), 0);
    assert_eq!(cache.peek(&"k1"), None);

    // 5. Exact weight == max_weight item lifecycle (including hit + insert of another item).
    assert_eq!(cache.insert("exact", (7, 100)), None);
    assert_eq!(cache.weight(), 100);
    assert_eq!(cache.get(&"exact"), Some(&(7, 100)));
    assert_eq!(cache.insert("small", (8, 1)), None);
    assert!(cache.weight() <= 100);
    assert_eq!(cache.peek(&"small"), Some(&(8, 1)));

    // 6. u64::MAX capacity overflow safety
    let mut huge_cap = S3Fifo::with_weigher(u64::MAX, ZeroBuildHasher, TupleWeigher);
    assert_eq!(huge_cap.insert("a", (1, u64::MAX / 2 + 10)), None);
    assert_eq!(huge_cap.insert("b", (2, u64::MAX / 2 + 10)), None);
    assert_eq!(huge_cap.len(), 1);
    assert_eq!(huge_cap.weight(), u64::MAX / 2 + 10);
    assert_eq!(huge_cap.peek(&"b"), Some(&(2, u64::MAX / 2 + 10)));
}

struct NaiveFifo {
    cap: usize,
    queue: VecDeque<usize>,
    map: HashMap<usize, usize>,
}

impl NaiveFifo {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            queue: VecDeque::with_capacity(cap),
            map: HashMap::with_capacity(cap),
        }
    }

    fn get(&self, k: &usize) -> Option<&usize> {
        self.map.get(k)
    }

    fn insert(&mut self, k: usize, v: usize) {
        if let Some(old) = self.map.get_mut(&k) {
            *old = v;
            return;
        }
        if self.map.len() == self.cap {
            if let Some(evicted) = self.queue.pop_front() {
                self.map.remove(&evicted);
            }
        }
        self.queue.push_back(k);
        self.map.insert(k, v);
    }
}

struct NaiveLru {
    cap: usize,
    order: VecDeque<usize>,
    map: HashMap<usize, usize>,
}

impl NaiveLru {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            order: VecDeque::with_capacity(cap),
            map: HashMap::with_capacity(cap),
        }
    }

    fn touch(&mut self, k: usize) {
        if let Some(pos) = self.order.iter().position(|&x| x == k) {
            self.order.remove(pos);
        }
        self.order.push_back(k);
    }

    fn get(&mut self, k: &usize) -> Option<&usize> {
        if self.map.contains_key(k) {
            self.touch(*k);
            self.map.get(k)
        } else {
            None
        }
    }

    fn insert(&mut self, k: usize, v: usize) {
        if let Some(old) = self.map.get_mut(&k) {
            *old = v;
            self.touch(k);
            return;
        }
        if self.map.len() == self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
        self.order.push_back(k);
        self.map.insert(k, v);
    }
}

/// Generates Zipfian-like integer key in `0..n` via inverse-power sampling.
fn sample_zipf(rng: &mut Rng, n: usize) -> usize {
    let u = (rng.next_u64() as f64) / (u64::MAX as f64);
    let idx = (u.powf(1.6) * (n as f64)) as usize;
    idx.min(n - 1)
}

#[test]
fn scan_resistance_hit_rate_vs_fifo_and_lru() {
    const CAP: usize = 1_000;
    const HOT_KEYS: usize = 500;
    const SCAN_KEYS: usize = 5_000;

    let mut s3 = S3Fifo::new(CAP);
    let mut fifo = NaiveFifo::new(CAP);
    let mut lru = NaiveLru::new(CAP);

    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
    let mut trace = Vec::with_capacity(12_000);

    // Warm up the 500-key hot working set (2,000 Zipf accesses).
    for _ in 0..2_000 {
        trace.push(sample_zipf(&mut rng, HOT_KEYS));
    }
    // 5 periodic sequential scan bursts of 1,000 one-hit-wonder keys each (5,000 scan keys total),
    // interleaved with 1,000 hot Zipf accesses per burst.
    for burst in 0..5 {
        for s in 0..(SCAN_KEYS / 5) {
            trace.push(100_000 + burst * 1_000 + s);
        }
        for _ in 0..1_000 {
            trace.push(sample_zipf(&mut rng, HOT_KEYS));
        }
    }

    let mut s3_hits = 0usize;
    let mut fifo_hits = 0usize;
    let mut lru_hits = 0usize;

    for &k in &trace {
        if s3.get(&k).is_some() {
            s3_hits += 1;
        } else {
            s3.insert(k, k);
        }

        if fifo.get(&k).is_some() {
            fifo_hits += 1;
        } else {
            fifo.insert(k, k);
        }

        if lru.get(&k).is_some() {
            lru_hits += 1;
        } else {
            lru.insert(k, k);
        }
    }

    let total = trace.len() as f64;
    let s3_rate = s3_hits as f64 / total;
    let fifo_rate = fifo_hits as f64 / total;
    let lru_rate = lru_hits as f64 / total;

    eprintln!(
        "Scan-resistance hit rates (total={}): S3-FIFO={:.2}%, FIFO={:.2}%, LRU={:.2}%",
        trace.len(),
        s3_rate * 100.0,
        fifo_rate * 100.0,
        lru_rate * 100.0
    );

    // S3-FIFO protects the promoted hot working set in Main from the 5,000-key scan bursts.
    assert!(
        s3_rate > fifo_rate + 0.15,
        "expected S3-FIFO ({:.3}) to dramatically beat FIFO ({:.3})",
        s3_rate,
        fifo_rate
    );
    assert!(
        s3_rate > lru_rate + 0.15,
        "expected S3-FIFO ({:.3}) to dramatically beat LRU ({:.3})",
        s3_rate,
        lru_rate
    );
}

#[test]
fn heavy_randomized_churn_and_borrow_lookup() {
    const CAP: usize = 256;
    let mut cache: S3Fifo<String, usize> = S3Fifo::new(CAP);
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

    for step in 0..50_000usize {
        let key_id = rng.gen_range(600);
        let key_str = format!("key-{key_id}");
        let key_ref: &str = key_str.as_str();

        match rng.gen_range(100) {
            0..=34 => {
                // insert
                let existed = cache.peek(key_ref).copied();
                let new_val = step;
                let prev = cache.insert(key_str.clone(), new_val);
                assert_eq!(prev, existed);
                assert_eq!(cache.peek(key_ref), Some(&new_val));
            }
            35..=59 => {
                // get via Borrow<str>
                let peeked = cache.peek(key_ref).copied();
                let got = cache.get(key_ref).copied();
                assert_eq!(got, peeked);
            }
            60..=69 => {
                // get_mut via Borrow<str>
                let peeked = cache.peek(key_ref).copied();
                if let Some(v) = cache.get_mut(key_ref) {
                    assert_eq!(Some(*v), peeked);
                    *v = v.wrapping_add(1);
                    assert_eq!(cache.peek(key_ref).copied(), Some(peeked.unwrap().wrapping_add(1)));
                } else {
                    assert_eq!(peeked, None);
                }
            }
            70..=84 => {
                // remove via Borrow<str>
                let peeked = cache.peek(key_ref).copied();
                let removed = cache.remove(key_ref);
                assert_eq!(removed, peeked);
                assert_eq!(cache.peek(key_ref), None);
                assert!(!cache.contains_key(key_ref));
            }
            85..=97 => {
                // get_or_insert_with
                let peeked = cache.peek(key_ref).copied();
                let val_ref = cache.get_or_insert_with(key_str.clone(), || step + 7);
                if let Some(expected) = peeked {
                    assert_eq!(*val_ref, expected);
                } else {
                    assert_eq!(*val_ref, step + 7);
                }
            }
            _ => {
                // rare clear (~2%)
                if rng.gen_range(10) == 0 {
                    cache.clear();
                    assert_eq!(cache.len(), 0);
                    assert_eq!(cache.weight(), 0);
                }
            }
        }

        // Check structural invariants on every step (cheap for CAP=256 every 50 steps, and basic every step).
        assert!(cache.len() <= CAP);
        assert_eq!(cache.weight(), cache.len() as u64);

        if step % 250 == 0 || step == 49_999 {
            let mut seen = HashSet::new();
            let mut count = 0usize;
            for (k, v) in &cache {
                assert!(seen.insert(k.clone()), "duplicate key in iter: {k}");
                assert_eq!(cache.peek(k.as_str()), Some(v));
                assert!(cache.contains_key(k.as_str()));
                count += 1;
            }
            assert_eq!(count, cache.len());
            assert_eq!(cache.iter().len(), cache.len());
        }
    }
}

#[test]
fn heavy_weighted_randomized_churn() {
    const MAX_WEIGHT: u64 = 500;
    let mut cache = S3Fifo::with_weigher(
        MAX_WEIGHT,
        <s3fifo::DefaultBuildHasher as Default>::default(),
        TupleWeigher,
    );
    let mut rng = Rng::new(0x0F0E_0D0C_0B0A_0908);

    for step in 0..20_000usize {
        let key = rng.gen_range(200);
        let weight = rng.next_u64() % 120; // includes 0..=119
        match rng.gen_range(10) {
            0..=4 => {
                let _ = cache.insert(key, (key * 13, weight));
            }
            5..=7 => {
                let _ = cache.get(&key);
            }
            8 => {
                let _ = cache.remove(&key);
            }
            _ => {
                let _ = cache.try_get_or_insert_with(key, || (key * 13, weight));
            }
        }
        assert!(cache.weight() <= MAX_WEIGHT);
        if step % 200 == 0 || step == 19_999 {
            let sum: u64 = cache.iter().map(|(_, v)| v.1).sum();
            assert_eq!(sum, cache.weight());
            assert_eq!(cache.iter().count(), cache.len());
        }
    }
}

#[test]
fn multithreaded_rwlock_concurrent_reads_and_writes() {
    const CAP: usize = 512;
    const KEY_SPACE: usize = 1_024;

    let cache = Arc::new(RwLock::new(S3Fifo::new(CAP)));
    {
        let mut guard = cache.write().unwrap();
        for k in 0..CAP {
            guard.insert(k, k * 17);
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();

    // 8 concurrent reader threads exercising &self get() (AtomicU8 freq bumping).
    for tid in 0..8usize {
        let cache = Arc::clone(&cache);
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0xABCD_0000 + tid as u64);
            let mut ops = 0usize;
            while !stop.load(Ordering::Relaxed) || ops < 10_000 {
                let k = rng.gen_range(KEY_SPACE);
                let guard = cache.read().unwrap();
                if let Some(&v) = guard.get(&k) {
                    assert_eq!(v, k * 17);
                }
                let _ = guard.peek(&k);
                ops += 1;
                if ops >= 30_000 {
                    break;
                }
            }
        }));
    }

    // 1 writer thread mutating via write lock.
    let writer_cache = Arc::clone(&cache);
    let writer_stop = Arc::clone(&stop);
    let writer = thread::spawn(move || {
        let mut rng = Rng::new(0x9999_8888_7777_6666);
        for step in 0..10_000usize {
            let k = rng.gen_range(KEY_SPACE);
            let mut guard = writer_cache.write().unwrap();
            match step % 5 {
                0..=2 => {
                    guard.insert(k, k * 17);
                }
                3 => {
                    if let Some(v) = guard.get_mut(&k) {
                        assert_eq!(*v, k * 17);
                    }
                }
                _ => {
                    guard.remove(&k);
                }
            }
            assert!(guard.len() <= CAP);
        }
        writer_stop.store(true, Ordering::Relaxed);
    });

    writer.join().expect("writer thread panicked");
    for h in handles {
        h.join().expect("reader thread panicked");
    }

    let final_guard = cache.read().unwrap();
    assert!(final_guard.len() <= CAP);
    assert_eq!(final_guard.weight(), final_guard.len() as u64);
    assert_eq!(final_guard.iter().count(), final_guard.len());
    for (&k, &v) in final_guard.iter() {
        assert_eq!(v, k * 17);
    }
}
