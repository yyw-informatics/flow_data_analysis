# Data

`raw_flow_data.csv` is **100% synthetic**. It contains no real study data of
any kind.

It is produced by a seeded biological simulator, `scripts/01_generate_data.py`,
from a single random seed defined in `config.yaml` (`generator.seed`). Because
the seed is fixed, the file is fully reproducible: regenerating it always yields
the identical dataset.

To regenerate it:

```bash
make data
```

(or run `python scripts/01_generate_data.py` directly).
