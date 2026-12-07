# Original run-specific configurations

The original Q5, Q5.5 and P4 contracts must be supplied separately if you execute the historical reference pipelines. They are not inferred from final test results. Their original integrity fields must remain intact.

For configurations you already possess:

```bash
python scripts/import_reference_configs.py --source-home /path/to/original_T02_code
```

The imported JSON files are ignored by git. The public `protocols/` directory separately provides published split IDs, fixed mismatch maps, checkpoint digests and final primary/sensitivity aggregate endpoints. It is not a replacement for all original run-specific contracts, image metadata, caches and frozen model tensors.
