install:
	pip install -r requirements.txt

train:
	python src/train.py

evaluate:
	python src/evaluate.py

test:
	pytest tests/

run:
	make train
	make evaluate
	make test