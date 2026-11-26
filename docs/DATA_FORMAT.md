# Dataset Layout & Manifest Format

This repository does **not** redistribute raw water-meter crop images. To run training or evaluation on your own local copy of the dataset, place files under `./data/` with the following structure:

```text
data/
├── crops/                     # In-domain ViWMD register crops
│   ├── train/...
│   ├── valid/...
│   ├── test/...
│   └── cross/...              # Re-cropped Yandex.Toloka cross-domain crops
└── manifests/
    ├── train_list.txt         # 2,445 lines
    ├── valid_list.txt         # 409 lines
    ├── test_list.txt          # 585 lines
    └── crossdata_curated_list.txt  # 1,145 lines
```

Each manifest file is tab-separated (`relative_image_path<TAB>ground_truth_digits`), for example:

```text
test/crop_000001.jpg	01234
```

Labels contain only the whole-cubic-metre (black drum) digits `0`–`9` (maximum length 8 digits).
