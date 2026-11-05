# Release naming and historical results

The final release uses descriptive module, configuration and study identifiers. This is an editorial naming change: tensor operations, model state keys, initialization streams, hyperparameters, datasets, measurements and checkpoint selection remain the same. The result tables retain the actual source/config/checkpoint hashes from training, rather than pretending that the renamed release produced new measurements.

Exact original training snapshots, historical identifiers and the old-to-new filename map are preserved in the private work repository. Use those snapshots to audit original source hashes or load any historical checkpoint still held externally; strict checkpoint metadata/source guards are not relaxed to disguise renamed identifiers. Fresh runs use the current config names and current source fingerprint.

The headline A-G result measurements are unchanged. No training or TEST evaluation was performed for this naming update.
