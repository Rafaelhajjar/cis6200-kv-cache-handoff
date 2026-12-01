# Poster draft04

The PDF is a one-page36×24inch landscape poster; the SVG is directly editable. Scientific results and qualifications are preserved from the December1 draft.

To rebuild after setting up Python3.12:

```bash
python -m pip install -r poster/requirements.txt
python poster/build_poster.py
```

Use an activated environment, or its explicit Python executable. The builder uses only the aggregate evidence already included in this repository. It does not load models or run experiments. Output defaults to `poster/`; set `CIS6200_POSTER_OUTPUT` for another destination.

Arial is used when available; DejaVu Sans and Liberation Sans are supported alternatives. Font substitution can affect layout, so inspect a rebuilt PDF before printing. The packaged PDF/preview/SVG remain the exact accepted source bytes. On the source Mac, the portable builder reproduced the packaged SVG byte-for-byte. The PDF is still a working research draft; print requirements and final author approval are separate.

The portable drawing helpers were extracted from the original poster builders to remove private absolute paths and obsolete import-time dependencies on older raw predictions. No research score, diagram operation or scientific conclusion was changed.
