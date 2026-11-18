# Frozen Own + source-only residual Linear

GPU: Intel(R) Iris(R) Xe Graphics (directml); frozen checkpoint SHA-256: `f02e70a6724bfd1b82390d7934d12c2aedfda2f17fe23da9fc8b82122a293675`.

| Split | Pair | MSE Own | MSE current mixer | MSE residual Linear | Best epoch |
|---|---|---:|---:|---:|---:|
| validation | OT -> MUFL | 0.626408916 | 0.617704757 | 0.626408911 | 0 |
| validation | OT -> HUFL | 0.622031200 | 0.617272600 | 0.622031201 | 0 |
| test | OT -> MUFL | 0.781554457 | 0.781039516 | 0.781554450 | 0 |
| test | OT -> HUFL | 0.755709122 | 0.755145658 | 0.755709123 | 0 |
