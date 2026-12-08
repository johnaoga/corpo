# Shortcuts. Run compute targets inside a job on shared clusters.
.PHONY: install test examples report check rebuild index dist clean

install:            ## editable install with the pinned versions used for the paper
	pip install -r requirements-lock.txt && pip install -e ".[dev]"

test:               ## unit tests (~10 s)
	pytest -q tests/unit

examples:           ## the offline examples (book club, your data, mini study)
	python examples/01_book_club.py
	python examples/02_your_data.py
	bash examples/03_mini_study/run.sh

report:             ## tables + figures + check against the paper, from report/data
	bash report/make_all.sh

rebuild:            ## rebuild report/data from a results root: make rebuild RESULTS=<archive>/v3_results
	bash report/rebuild_data.sh $(RESULTS) report/data_rebuilt && bash report/make_all.sh report/data_rebuilt

index:              ## experiments/conditions.csv, STUDIES.md, studies.csv
	python experiments/list_conditions.py && python experiments/paper_runs.py index

dist:               ## sdist + wheel for PyPI
	python -m build && twine check dist/*

clean:
	rm -rf build dist src/*.egg-info examples/work examples/work_ml1m report/data_rebuilt report/out_rerun
