# Data

This folder is git-ignored apart from this file. `python scripts/download_data.py`
recreates it:

```
data/
├── raw/CrisisMMD_v2.0/     # images (data_image/) and per-event annotation TSVs
├── splits/                 # official task_*_text_img_agreed_lab_{train,dev,test}.tsv
└── missing_images.tsv      # split rows whose image file could not be found
```

## Provenance

The original CrisisNLP download links no longer resolve, so the script uses two
pinned sources.

| Content | Source | Pin |
|---|---|---|
| Images, per-event annotations | Hugging Face `QCRI/CrisisMMD` (v2.0) | revision `10a5626` |
| Agreed-label task splits | public mirror `surajjunni/crisisMMD` | commit `6c7adaf`, SHA-256 per file |

The Hugging Face release only ships the *all-label* splits (13,608 / 2,237 / 2,237),
so the agreed-label TSVs come from the mirror. We checked them against the Hugging
Face annotations before use:

* row counts match the coursework brief exactly
  (informative 9,601 / 1,573 / 1,534; humanitarian 6,126 / 998 / 955);
* dev and test contain exactly the examples whose text and image labels agree in the
  Hugging Face per-event annotations, and every tweet text matches;
* 9,594 of the 9,601 informative training examples are reproduced; the remaining
  differences come from label revisions between dataset releases.

## Label set

The humanitarian TSVs use the original eight labels. Following the brief and
Ofli et al. (2020) we merge them into five classes:

| Original label | Class used |
|---|---|
| `injured_or_dead_people`, `missing_or_found_people` | `affected_individuals` |
| `vehicle_damage` | `infrastructure_and_utility_damage` |

After merging, the test split contains nine `affected_individuals` examples,
as stated in the brief.
