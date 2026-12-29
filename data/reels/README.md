# Organized Reels Corpus (`data/reels/`)

- `media/`: Authorized local `.mp4` reel videos (`131` files).
- `reels.txt`: Input list of Instagram reel/post URLs.
- `manifest.jsonl`: Generated JSONL manifest mapping `source_url` -> `media/<filename>.mp4` (`122` matched entries).

## Processing Command

```bash
python scripts/run.py ingest --input data/reels/reels.txt --manifest data/reels/manifest.jsonl --output-dir reel-results --profile local --device cuda --resume --retry-failed
```
