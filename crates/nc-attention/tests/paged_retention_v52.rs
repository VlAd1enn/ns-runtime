use nc_attention::{KvPage, PagedKvCache};
use nc_core::ModelConfig;

#[test]
fn paged_read_rejects_bad_coordinates_and_short_outputs_without_partial_writes() {
    let cfg = ModelConfig::default();
    let mut kv = PagedKvCache::new(&cfg, 16, 2).unwrap();
    let row = vec![1.0; cfg.kv_dim()];
    let mut k = vec![10.0; cfg.kv_dim()];
    let mut v = vec![20.0; cfg.kv_dim()];
    kv.write_token(0, 0, &row, &row).unwrap();
    for (layer, pos) in [(0, 1), (cfg.n_layers, 0), (usize::MAX, usize::MAX)] {
        assert!(!kv.read_token(layer, pos, &mut k, &mut v));
    }
    assert!(!kv.read_token(0, 0, &mut k[..1], &mut v));
    assert!(!kv.read_token(0, 0, &mut k, &mut v[..1]));
    assert!(k.iter().all(|&x| x == 10.0));
    assert!(v.iter().all(|&x| x == 20.0));
    assert!(PagedKvCache::new(&cfg, 1, usize::MAX).is_err());
    assert!(KvPage::try_new(usize::MAX, 2, 1).is_err());
}

#[test]
fn reset_retained_payload_is_visible_reusable_and_trimmable_without_affecting_fork() {
    let cfg = ModelConfig {
        n_layers: 1,
        d_model: 8,
        n_heads: 2,
        n_kv_heads: 1,
        ..ModelConfig::default()
    };
    let mut kv = PagedKvCache::new(&cfg, 16, 2).unwrap();
    let row = vec![0.5; cfg.kv_dim()];
    kv.write_token(0, 0, &row, &row).unwrap();
    let fork = kv.fork_shared_prefix();
    let one = kv.live_page_bytes();
    kv.write_token(0, 2, &row, &row).unwrap();
    kv.write_token(0, 4, &row, &row).unwrap();
    assert_eq!(kv.allocated_bytes(), 3 * one);
    kv.reset();
    assert_eq!(
        (
            kv.live_page_bytes(),
            kv.idle_page_bytes(),
            kv.allocated_bytes()
        ),
        (0, 2 * one, 2 * one)
    );
    assert_eq!(
        kv.clone().allocated_bytes(),
        0,
        "idle pages must not be copied"
    );
    assert_eq!(kv.trim_free_pages(1), one);
    kv.write_token(0, 0, &row, &row).unwrap();
    assert_eq!((kv.allocated_bytes(), kv.idle_page_bytes()), (one, 0));
    kv.reset();
    assert_eq!(kv.trim_free_pages(0), one);
    assert_eq!(kv.allocated_bytes(), 0);
    let mut k = vec![0.0; cfg.kv_dim()];
    let mut v = k.clone();
    assert!(fork.read_token(0, 0, &mut k, &mut v));
    assert_eq!(k, row);
    assert_eq!(v, row);
}
