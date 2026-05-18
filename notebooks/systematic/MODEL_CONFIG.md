# Model-Specific Configuration for Experiment 0 Notebooks

The exp0_8b.py notebook is the template. To create 1B and 3B versions,
change ONLY these lines at the top of Cell 2:

## 8B (exp0_8b.py) - needs A100
```
MODEL_ID = 'meta-llama/Llama-3.1-8B-Instruct'
MODEL_SHORT = '8b'
PRIMARY_LAYER = 19
TARGET_LAYERS = [0, 4, 8, 12, 16, 19, 22, 25, 28, 31]
```

## 3B (exp0_3b.py) - fits on T4
```
MODEL_ID = 'meta-llama/Llama-3.2-3B-Instruct'
MODEL_SHORT = '3b'
PRIMARY_LAYER = 16
TARGET_LAYERS = [0, 4, 8, 12, 16, 19, 22, 25, 27]
```

## 1B (exp0_1b.py) - fits on T4
```
MODEL_ID = 'meta-llama/Llama-3.2-1B-Instruct'
MODEL_SHORT = '1b'
PRIMARY_LAYER = 9
TARGET_LAYERS = [0, 2, 4, 6, 8, 10, 12, 14, 15]
```

Everything else is identical across the three notebooks.
