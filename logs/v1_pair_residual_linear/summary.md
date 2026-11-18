# Frozen Own + source-only residual Linear

GPU: Intel(R) Iris(R) Xe Graphics (directml); frozen checkpoint SHA-256: `f02e70a6724bfd1b82390d7934d12c2aedfda2f17fe23da9fc8b82122a293675`.

| Split | Pair | MSE Own | MSE current mixer | MSE residual Linear | Best epoch |
|---|---|---:|---:|---:|---:|
| validation | OT -> MUFL | 0.626408916 | 0.617704757 | 0.657726442 | 1 |
| validation | OT -> HUFL | 0.622031200 | 0.617272600 | 0.646125785 | 1 |
| test | OT -> MUFL | 0.781554457 | 0.781039516 | 0.860901776 | 1 |
| test | OT -> HUFL | 0.755709122 | 0.755145658 | 0.823487131 | 1 |
