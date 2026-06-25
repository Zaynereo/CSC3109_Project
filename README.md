# CSC3109 Machine Learning Group Project — Aerial Scene Recognition

4-Class Image Classification: football_field, tennis_court, baseball_field, basketball_court

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Training
```bash
.venv/bin/python src/train.py --model custom_cnn
.venv/bin/python src/train.py --model resnet18
.venv/bin/python src/train.py --model mobilenetv3
.venv/bin/python src/train.py --model densenet121
.venv/bin/python src/train.py --model ensemble
```

## Evaluation
```bash
.venv/bin/python src/evaluate.py --model custom_cnn
.venv/bin/python src/evaluate.py --model resnet18
.venv/bin/python src/evaluate.py --model mobilenetv3
.venv/bin/python src/evaluate.py --model densenet121
.venv/bin/python src/evaluate.py --model ensemble
```

## Deployment
```bash
docker build -t csc3109-aerial-classifier:1.0 .
docker run -p 8501:8501 csc3109-aerial-classifier:1.0
```
