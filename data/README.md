# Dataset notes

`dataset.csv` is the small starter dataset used by the project. It has 486 example rows and three columns: `text`, `language`, and `script_type`. The examples were assembled for this educational project; they are not a representative corpus or an independently sourced benchmark.

`processed_dataset.csv` is a generated preprocessing artifact from the notebook. The training script reads `dataset.csv` directly and applies the same normalization before fitting.

If you replace or extend this data, document its source, license, collection method, and any filtering. Keep a genuinely independent test set for performance claims. Do not put private, personal, or restricted data in this repository.
