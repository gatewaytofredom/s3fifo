# s3fifo

Zero-dependency, `#![no_std]` (+ `alloc`) implementation of the **S3-FIFO** cache eviction algorithm (Yang et al., SOSP '23) in Rust, featuring SIMD-accelerated SwissTable probing, `&self` reads, and optional weighted eviction.

## Highlights

- **Zero dependencies** — `[dependencies]` is completely empty. Includes a self-contained open-addressed SwissTable-style index table and $O(1)$ ghost queue.
- **`#![no_std]` compatible** — builds cleanly with `--no-default-features` using `alloc` and a deterministic SplitMix64-finalized FNV-1a `DefaultBuildHasher` (or `std::collections::hash_map::RandomState` with the default `std` feature).
- **`&self` reads (`RwLock`-friendly)** — `get(&self, &Q)` updates per-entry 2-bit saturating frequency counters via relaxed `AtomicU8` operations, enabling concurrent readers under `RwLock::read()`.
- **SIMD-accelerated SwissTable probing** — 16-byte control-byte group matching using x86-64 SSE2 (with optional AVX2 32-byte kernels), ARM64 NEON, and a portable 8-byte SWAR scalar fallback.
- **Zero-`unsafe` escape hatch** — enable `--features pure-rust` to force the SWAR scalar backend with `#![forbid(unsafe_code)]`.
- **Weighted eviction** — implement `Weigher<K, V>` for byte-budgeted or variable-cost caches alongside count-based capacity.
- **Scan resistant & $O(1)$ operations** — flat `Vec` slab with `u32` doubly-linked Small/Main FIFOs; one-hit scan items are filtered in Small without polluting Main.

## Quick Start

Add `s3fifo` to your `Cargo.toml`:

```toml
[dependencies]
s3fifo = "0.1"
```

### Count-based cache

```rust
use s3fifo::S3Fifo;

let mut cache = S3Fifo::new(1_000);
cache.insert("alpha", 1);
cache.insert("beta", 2);

// `get` only takes `&self`!
assert_eq!(cache.get(&"alpha"), Some(&1));
assert_eq!(cache.peek(&"beta"), Some(&2));

cache.remove(&"beta");
assert_eq!(cache.len(), 1);
```

### Weighted cache (`no_std` or `std`)

```rust
use s3fifo::{DefaultBuildHasher, S3Fifo, Weigher};

struct ByteWeigher;
impl Weigher<String, Vec<u8>> for ByteWeigher {
    fn weight(&self, key: &String, value: &Vec<u8>) -> u64 {
        (key.len() + value.len()) as u64
    }
}

let mut cache = S3Fifo::with_weigher(64 * 1024, DefaultBuildHasher::default(), ByteWeigher);
cache.insert("blob".to_string(), vec![0u8; 1024]);
assert_eq!(cache.weight(), 1028);
```

## Feature Flags

| Feature | Default | Description |
| --- | --- | --- |
| `std` | Yes | Uses `std::collections::hash_map::RandomState` as `DefaultBuildHasher` and runtime CPU feature checks where applicable. Disable with `--no-default-features` for `#![no_std]` + `alloc`. |
| `pure-rust` | No | Uses the portable 8-byte SWAR backend instead of `x86_64`/`aarch64` SIMD intrinsics and enables `#![forbid(unsafe_code)]`. |

## Benchmarks

Measured with `cargo run --release --example bench` on **12th Gen Intel Core i5-12400** (Linux):

### Default (`x86_64` SIMD SSE2)

| Benchmark | Throughput | Latency | Notes |
| --- | --- | --- | --- |
| `get_hit` (10K entries, 10M ops) | **67.20 Mops/s** | **14.88 ns/op** | 100% cache hits via `&self` |
| `get_hit` (100K entries, 10M ops) | **33.05 Mops/s** | **30.26 ns/op** | 100% cache hits via `&self` |
| `mixed_80_20_zipf` (cap=10K, universe=50K, 5M ops) | **14.38 Mops/s** | **69.55 ns/op** | 54.68% `get` hit rate |
| `mixed_80_20_zipf` (cap=100K, universe=500K, 5M ops) | **8.67 Mops/s** | **115.40 ns/op** | 55.57% `get` hit rate |

### `--features pure-rust` (SWAR scalar, `#![forbid(unsafe_code)]`)

| Benchmark | Throughput | Latency | Notes |
| --- | --- | --- | --- |
| `get_hit` (10K entries, 10M ops) | **61.28 Mops/s** | **16.32 ns/op** | 100% cache hits via `&self` |
| `get_hit` (100K entries, 10M ops) | **30.86 Mops/s** | **32.40 ns/op** | 100% cache hits via `&self` |
| `mixed_80_20_zipf` (cap=10K, universe=50K, 5M ops) | **12.63 Mops/s** | **79.18 ns/op** | 54.68% `get` hit rate |
| `mixed_80_20_zipf` (cap=100K, universe=500K, 5M ops) | **7.63 Mops/s** | **131.04 ns/op** | 55.57% `get` hit rate |

## License

Licensed under the [MIT License](LICENSE).
