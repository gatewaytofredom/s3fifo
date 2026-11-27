use std::hint::black_box;
use std::time::Instant;

use s3fifo::S3Fifo;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn bench_get_hits(entries: usize, ops: usize) {
    let mut cache: S3Fifo<u64, u64> = S3Fifo::new(entries);
    for k in 0..(entries as u64) {
        cache.insert(k, k.wrapping_mul(3));
    }

    // Pre-generate pseudo-random hit keys so RNG cost is outside the timed loop.
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mask_mod = entries as u64;
    let queries: Vec<u64> = (0..1_048_576)
        .map(|_| rng.next_u64() % mask_mod)
        .collect();

    // Warmup
    let mut acc = 0u64;
    for &k in queries.iter().take(100_000) {
        if let Some(&v) = cache.get(&k) {
            acc = acc.wrapping_add(v);
        }
    }
    black_box(acc);

    let start = Instant::now();
    let mut sum = 0u64;
    let mut i = 0usize;
    let q_mask = queries.len() - 1;
    while i < ops {
        let k = queries[i & q_mask];
        if let Some(&v) = cache.get(&k) {
            sum = sum.wrapping_add(v);
        }
        i += 1;
    }
    black_box(sum);
    let elapsed = start.elapsed();

    let secs = elapsed.as_secs_f64();
    let ops_per_sec = (ops as f64) / secs;
    let ns_per_op = (secs * 1e9) / (ops as f64);
    println!(
        "get_hit ({entries:>6} entries, {ops} ops): {:>10.2} Mops/s ({ns_per_op:.2} ns/op)",
        ops_per_sec / 1e6
    );
}

fn bench_mixed_zipf(capacity: usize, key_universe: usize, ops: usize) {
    let mut cache: S3Fifo<u64, u64> = S3Fifo::new(capacity);
    let mut rng = Rng::new(0xCAFE_BABE_DEAD_BEEF);

    // Precompute 1M (op_is_get, key) pairs using a skewed Zipf-like distribution.
    let mut workload = Vec::with_capacity(1_048_576);
    let u_f64 = key_universe as f64;
    for _ in 0..1_048_576 {
        let is_get = (rng.next_u64() % 100) < 80;
        let u = (rng.next_u64() as f64) / (u64::MAX as f64);
        // Skewed power-law: ~80% of accesses hit the hottest ~20% of the key universe.
        let key = ((u.powf(3.2) * u_f64) as u64).min((key_universe - 1) as u64);
        workload.push((is_get, key));
    }

    // Warmup
    for &(is_get, key) in workload.iter().take(capacity * 2) {
        if is_get {
            if cache.get(&key).is_none() {
                cache.insert(key, key);
            }
        } else {
            cache.insert(key, key);
        }
    }

    let start = Instant::now();
    let mut hits = 0usize;
    let mut gets = 0usize;
    let w_mask = workload.len() - 1;
    let mut acc = 0u64;

    for i in 0..ops {
        let (is_get, key) = workload[i & w_mask];
        if is_get {
            gets += 1;
            if let Some(&v) = cache.get(&key) {
                hits += 1;
                acc = acc.wrapping_add(v);
            } else {
                cache.insert(key, key);
            }
        } else {
            cache.insert(key, key);
        }
    }
    black_box(acc);
    let elapsed = start.elapsed();

    let secs = elapsed.as_secs_f64();
    let ops_per_sec = (ops as f64) / secs;
    let ns_per_op = (secs * 1e9) / (ops as f64);
    let hit_rate = (hits as f64) * 100.0 / (gets as f64);
    println!(
        "mixed_80_20_zipf (cap={capacity}, universe={key_universe}, {ops} ops): {:>6.2} Mops/s ({ns_per_op:.2} ns/op), get hit_rate={hit_rate:.2}%",
        ops_per_sec / 1e6
    );
}

fn main() {
    let backend = if cfg!(feature = "pure-rust") {
        "pure-rust (SWAR scalar)"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64 SIMD (SSE2/AVX2)"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64 SIMD (NEON)"
    } else {
        "scalar fallback"
    };
    println!("s3fifo benchmark — backend: {backend}");
    bench_get_hits(10_000, 10_000_000);
    bench_get_hits(100_000, 10_000_000);
    bench_mixed_zipf(10_000, 50_000, 5_000_000);
    bench_mixed_zipf(100_000, 500_000, 5_000_000);
}
