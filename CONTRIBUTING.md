# Contributing

Keep changes focused on local voiceover editing. Explain the problem, provide a small reproduction, and add a regression test for changed behavior.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m py_compile app.py voicegit_core.py
```

Core tests must not import a speech model or download assets. For synthesis issues, report OS, Python/package versions, selected device, a short non-sensitive script, and the actual error. Do not attach private or unconsented recordings. Synthetic tones can reproduce audio-math and stitching problems.

Keep takes immutable. Any synthesis input change must invalidate reuse of its previous take. Useful next contributions include saved project recipes, resumable batches, take-history browsing, and SRT export.
