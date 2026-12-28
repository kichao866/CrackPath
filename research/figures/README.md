# Figure sources

[Fig01](Figures/Fig01/) through [Fig12](Figures/Fig12/) each have a drawing script. The [source tables](../../results/figures/) follow the same numbering. Run from the repository root.

```bash
python -m pip install numpy pandas matplotlib pillow
python research/figures/render.py --lang en --format pdf
python research/figures/render.py 6 8 11 --format svg,png --output outputs/plots
```

The default builds Figures 3, 6, 7, 8, 9 and 11 using the included files. [PNG exports](../../assets/) are available for these six figures. Select `--lang both` for English and Chinese when a Chinese font such as SimSun or Noto Serif CJK SC is installed.

Figures 1, 2, 4, 5, 10 and 12 also use source imagery or reference-mask panels. [optional_inputs.json](optional_inputs.json) lists their local filenames and digests. Put the corresponding files under the indicated figure's data directory before requesting it explicitly. Source photography and full reference masks remain with the [dataset providers](../../docs/DATASET_PROTOCOL.md).

