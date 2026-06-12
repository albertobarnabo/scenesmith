PY := .venv/bin/python

data:
	python3 data/generate.py --per-family 48 --seed 11 --out data/out/candidates.jsonl
	python3 data/verify.py --in data/out/candidates.jsonl --out data/out/verified_synth.jsonl

harvest:
	python3 data/harvest.py --out data/out/wild_candidates.jsonl
	python3 data/verify.py --in data/out/wild_candidates.jsonl --out data/out/verified_wild.jsonl

splits:
	$(PY) data/build_splits.py data/out/verified_synth.jsonl data/out/verified_wild.jsonl --out-dir data/out

train:
	$(PY) -m mlx_lm lora -c training/lora.yaml 2>&1 | tee training/train.log

eval:
	$(PY) scripts/eval_compare.py --name base
	$(PY) scripts/eval_compare.py --name tuned --adapter-path adapters

.PHONY: data harvest splits train eval
