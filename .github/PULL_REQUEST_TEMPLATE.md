## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Type of Change

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Performance or memory optimization (include before/after measurements)
- [ ] Documentation / SDK / editor integration
- [ ] Breaking change

## Verification Checklist

- [ ] `cargo fmt --all --check` passes
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes with 0 warnings
- [ ] `cargo check -p ns-core --no-default-features`, `-p ns-cli --no-default-features`, and `-p ns-train --no-default-features` pass
- [ ] `cargo test --workspace` passes (new tests added for new behavior / regressions)
- [ ] Any new `unsafe` block includes a `// SAFETY:` comment and updates `UNSAFE_AUDIT.md`
- [ ] No model weights, checkpoints, or personal paths committed
