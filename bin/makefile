install:
	pip install -r requirements.txt
lint:
	pylint --disable=R,C .
format:
	black .
run:
	uvicorn main:app --reload