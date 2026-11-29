# Persian Intent Detection on MASSIVE

**Project year: 2025**

A Persian natural language understanding (NLU) project that fine-tunes multilingual BERT (mBERT) to classify virtual-assistant utterances into 60 intent categories. The model achieved **81.77% macro-F1** on the held-out MASSIVE `fa-IR` test split.

## Dataset

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) is Amazon Science's multilingual benchmark for intent classification and slot filling in virtual-assistant utterances. This experiment uses the Persian (`fa-IR`) configuration of the [MASSIVE dataset distribution used in the notebook](https://huggingface.co/datasets/qanastek/MASSIVE).

- **Task:** Single-label, 60-class intent classification over 18 scenarios, including alarms, weather, music, and transportation.
- **Input and target:** Persian utterance text (`utt`) → intent label (`intent`). Slot annotations are not used.
- **Official splits:** 11,514 training, 2,033 validation, and 2,974 test utterances.
- **Example:** `مرا جمعه ساعت نه صبح بیدار کن` → `alarm_set`.

## Method

1. **Data exploration:** Visualize the training-set intent distribution to inspect class imbalance.
2. **Preprocessing:** Tokenize utterances with the mBERT tokenizer, truncate to the supported length, and dynamically pad each batch.
3. **Fine-tuning:** Train `bert-base-multilingual-cased` with a 60-way sequence classification head using Hugging Face `Trainer`. Select the best checkpoint by validation macro-F1.
4. **Evaluation:** Report macro-F1 on validation and held-out test data. Macro-F1 weights each intent equally, regardless of its frequency.

## Results

| Model | Validation macro-F1 | Validation accuracy | Test macro-F1 |
| :--- | ---: | ---: | ---: |
| mBERT (`bert-base-multilingual-cased`) | 83.57% | 84.85% | 81.77% |

Scores are taken from the saved notebook outputs. Test accuracy was not reported.

## Notebook and reproduction notes

Start with [`m.ipynb`](m.ipynb), which contains data exploration, mBERT fine-tuning, evaluation, and sample predictions. The training run uses 40 epochs and a per-device batch size of 32. A CUDA GPU is recommended for fine-tuning.

The notebook was written for Colab. Before rerunning it, replace the hard-coded Google Drive paths in `TrainingArguments` with writable local paths. The saved run used an older Hugging Face stack; current-version compatibility has not been verified. The final interactive inference cells require minor device-handling fixes for a portable CPU/GPU run.

## Reference

FitzGerald et al. (2022). [MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages](https://arxiv.org/abs/2204.08582).
