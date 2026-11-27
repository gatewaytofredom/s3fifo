//! Entry weight calculation traits for weighted S3-FIFO eviction.

/// Computes the eviction weight of a cache entry.
pub trait Weigher<K, V> {
    /// Returns the weight of `(key, value)`.
    fn weight(&self, key: &K, value: &V) -> u64;
}

/// Default weigher assigning weight `1` to every entry (count-based capacity).
#[derive(Debug, Default, Copy, Clone)]
pub struct UnitWeigher;

impl<K, V> Weigher<K, V> for UnitWeigher {
    #[inline]
    fn weight(&self, _key: &K, _value: &V) -> u64 {
        1
    }
}
