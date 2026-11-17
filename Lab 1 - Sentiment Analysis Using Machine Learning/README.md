# Lab 1: Sentiment Analysis Using Machine Learning

This lab was my first practical NLP project. I implemented the lab sheet's traditional machine-learning workflow, then explored neural-network models in a separate deep-learning extension. Both notebooks use the same UCI source corpus and remove its 17 duplicate records, but their feature pipelines and evaluation splits differ, so their scores are not a controlled, direct comparison.

## 1. What I did

The lab-sheet objective was to practice basic NLP tasks. Its topic mentions text preprocessing, TF-IDF, and machine learning, while task 5 specifically asks for a bag-of-words (BOW) representation.

I worked with a labelled review dataset containing sentences from three sources:

- Amazon product reviews
- IMDb movie reviews
- Yelp restaurant reviews

The project was implemented in two separate notebooks:

1. `Sentiment Analysis - Traditional ML.ipynb`
2. `Sentiment Analysis - Deep Learning.ipynb`

Both notebooks use the same three source files and remove the 17 duplicate rows. The traditional notebook uses a stratified train/test split, while the additional deep-learning notebook uses separate training, validation, and test sets.

## 2. Dataset and problem definition

The dataset provides short review sentences labelled as:

- 1 = positive
- 0 = negative

The source text files are:

- `amazon_cells_labelled.txt`
- `imdb_labelled.txt`
- `yelp_labelled.txt`

Both notebooks combine the three source files into one DataFrame, initially containing 2,748 records. They check for missing text/labels and find 17 duplicate rows; both remove those duplicates, resulting in 2,731 records. The cleaned dataset has 1,376 positive and 1,355 negative labels.

### Dataset preparation differences

The traditional ML notebook makes an 80/20 stratified split of the 2,731 cleaned rows: 2,184 training and 547 test records. The deep-learning notebook makes a separate stratified split: 1,911 training, 410 validation, and 410 test records. Both splits use `random_state=42`, but the test sets are not the same examples or the same size, so the results should not be read as a strict head-to-head benchmark.

The dataset is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences).

The original dataset was created for the paper:

> Kotzias, D., Denil, M., De Freitas, N., and Smyth, P. (2015). From Group to Individual Labels using Deep Features.

The detailed source notes are in `sentiment+labelled+sentences/sentiment labelled sentences/readme.txt`.

## 3. Traditional machine learning implementation

The traditional ML notebook was built using scikit-learn. The workflow was:

- load all three text files
- concatenate them into a single review dataset
- inspect null values and duplicate rows, then remove missing records and the 17 duplicates
- create a `clean_text` column by lowercasing, removing punctuation/non-word characters, and normalizing whitespace
- display the original `text` and cleaned `clean_text` columns side by side
- inspect positive/negative examples and frequent words for each label
- make an 80/20 stratified train/test split with `random_state=42`: 2,184 training rows and 547 test rows
- remove stop words while preserving important sentiment words like `not`, `no`, and `never`
- convert text into features using `CountVectorizer`
- train multiple models in pipelines

### Models used

I compared five classical classifiers:

- Logistic Regression
- Multinomial Naive Bayes
- Complement Naive Bayes
- Linear SVM
- SGD Classifier

### Feature engineering

The task list in the lab sheet asks for a BOW representation, and the notebook uses `CountVectorizer` with a custom stop-word list and `ngram_range=(1, 2)` to capture individual words and word pairs. It does not use `TfidfVectorizer`; TF-IDF appears in the lab-sheet topic description, but was not implemented in the notebook.

### Evaluation setup

All five model pipelines are evaluated against the same held-out test split using:

- Accuracy
- Precision
- Recall
- F1 score

The notebook trained each pipeline and compared the results in a DataFrame.

### Traditional ML results

The notebook selects its best model by F1 score:

- Model selected by F1: Multinomial Naive Bayes
- Accuracy: 80.44%
- Precision: 79.65%
- Recall: 82.25%
- F1 score: 80.93% (0.8093)

The complete comparison, sorted by F1 score, was:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 80.44% | 79.65% | 82.25% | 80.93% |
| Logistic Regression | 80.62% | 81.48% | 79.71% | 80.59% |
| Complement Naive Bayes | 79.89% | 80.29% | 79.71% | 80.00% |
| SGD Classifier | 79.34% | 81.23% | 76.81% | 78.96% |
| Linear SVM | 78.43% | 77.82% | 80.07% | 78.93% |

Multinomial Naive Bayes was selected as the best model by F1 score (80.93%), while Logistic Regression had the highest accuracy (80.62%). Precision, recall, and F1 use positive sentiment (label `1`) as the positive class.

### Testing with new sentences

After selecting the model by F1, I tested it on four new review sentences that were not in the dataset. It predicted positive for “The battery life is amazing and the screen is beautiful” and “The product works perfectly and I am very happy”, and negative for “Worst food I have ever tasted, absolutely disgusting” and “The service was terrible and the product stopped working”. This demonstrates predictions on unseen text; these examples are not part of the held-out test metrics.

## 4. Deep learning implementation

The deep learning notebook was built with TensorFlow and Keras. It represents reviews as token sequences and learns word embeddings, rather than using the count-based feature representation in the traditional notebook.

### Workflow used

The implementation included:

- reading and combining all review files
- dropping rows with missing text/labels and removing 17 duplicate rows (2,748 rows down to 2,731)
- making a stratified split with `random_state=42`: 15% test first, then 17.65% of the remaining data for validation, giving 1,911 training, 410 validation, and 410 test records
- tokenizing text into integer sequences
- padding sequences to a fixed length
- training several recurrent and hybrid neural networks

The tokenizer is fitted on the training text, and then used to transform the validation and test text. This keeps those held-out texts out of tokenizer fitting.

### Models I compared

The notebook tested the following deep learning architectures:

- Bidirectional LSTM
- GRU
- Bidirectional GRU
- CNN + LSTM
- CNN + GRU

These models were trained with Keras using:

- `Embedding` layer
- recurrent layers (`LSTM`, `GRU`, `Bidirectional` variants)
- convolutional feature extraction in the hybrid models
- dense output layer with `sigmoid` activation for binary classification

### Training setup

The notebook used:

- early stopping to prevent overfitting
- learning-rate reduction when validation loss stopped improving
- threshold tuning on validation data for classification decisions
- classification metrics such as precision, recall, F1, and accuracy

The notebook reports binary precision, recall, and F1 with positive sentiment (label `1`) as the positive class. It also produces class-specific classification reports and evaluation plots for the CNN + LSTM model.

## 5. Deep learning results

The best-performing deep learning model in the saved output was:

- Model: CNN + LSTM
- Accuracy: 83.66%
- Precision: 80.97%
- Recall: 88.41%
- F1 score: 84.53%

The full model comparison from the notebook output was:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| CNN + LSTM | 83.66% | 80.97% | 88.41% | 84.53% |
| Bidirectional LSTM | 82.68% | 81.19% | 85.51% | 83.29% |
| CNN + GRU | 82.93% | 83.09% | 83.09% | 83.09% |
| GRU | 80.98% | 84.13% | 76.81% | 80.30% |
| Bidirectional GRU | 80.24% | 81.50% | 78.74% | 80.10% |

Among the deep-learning models tested, CNN + LSTM achieved the highest F1 score (84.53%) and recall (88.41%). The 88.41% recall is for positive reviews (label `1`); it does not mean that recall was equally high for both sentiment classes. In this model, convolution/max-pooling features and LSTM sequence features are processed in parallel and then combined. The classification report should be considered alongside the aggregate metrics when assessing both classes.

## 6. What I learned

This lab taught me several important lessons about NLP and sentiment analysis:

- Traditional ML methods can work very well on short text tasks when the feature representation is strong.
- Naive Bayes models are simple and competitive for text classification.
- Sequence-based models provide a way to use word order and learned embeddings in addition to the count-based features used by the traditional pipeline.
- Even a modest dataset can be used to explore multiple model families, but consistent data preparation and evaluation splits are needed for a fair comparison.
- Model choice mattered within these particular runs: CNN + LSTM had the highest F1 score among the tested neural models.
- Evaluation should not rely on one metric alone; precision, recall, and F1 provide a better picture than accuracy by itself.

I also learned that preprocessing and evaluation setup need to be recorded carefully. Although both notebooks use the same cleaned records, their feature pipelines and data splits differ, so the results do not isolate the effect of model architecture alone.

## 7. Final comparison

The table below summarizes the best saved result within each notebook's own experiment:

| Approach | Best Model | Accuracy | F1 Score |
|---|---|---:|---:|
| Traditional ML | Multinomial Naive Bayes | 80.44% | 80.93% |
| Additional deep learning | CNN + LSTM | 83.66% | 84.53% |

The CNN + LSTM model achieved the highest F1 score (84.53%) among the models tested in the additional deep-learning experiment, while Multinomial Naive Bayes achieved the highest F1 score (80.93%) in the traditional machine-learning experiment.

Although the deep-learning experiment produced numerically higher accuracy and F1 scores, these results should not be interpreted as a strictly controlled comparison. Both notebooks remove the same 17 duplicates and use 2,731 records, but they use different feature pipelines and evaluation splits: traditional ML uses 2,184 training and 547 test records, while deep learning uses 1,911 training, 410 validation, and 410 test records. The test sets are different. The results describe performance within each experiment; they do not prove that one approach is universally superior.

## 8. Files in this lab

- `Lab1.html` — the HTML portfolio page for this lab
- `README.md` — this detailed explanation of the work
- `Sentiment Analysis - Traditional ML.ipynb` — classical ML implementation
- `Sentiment Analysis - Deep Learning.ipynb` — deep learning implementation
- `sentiment+labelled+sentences/sentiment labelled sentences/` — dataset files and notes

## 9. How to run the notebooks

Install the third-party packages used by the notebooks:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow jupyter
```

The notebooks import Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and TensorFlow/Keras. The lab sheet also lists NLTK, but neither saved notebook imports it; the traditional notebook uses scikit-learn's English stop-word list instead. `re`, `random`, and `collections.Counter` are part of Python's standard library. TensorFlow availability and hardware support vary by operating system; CPU execution is sufficient for these notebooks.

Then open the project in Jupyter or VS Code and run each notebook cell in order:

```bash
jupyter notebook
```

Open either:

- `Sentiment Analysis - Traditional ML.ipynb`
- `Sentiment Analysis - Deep Learning.ipynb`

### Important note

Both notebooks now use relative paths to the included dataset files. Run them with the Lab 1 folder as the working directory so the `sentiment+labelled+sentences/sentiment labelled sentences/` paths resolve. The traditional notebook uses forward slashes; the deep-learning notebook uses Windows-style backslashes, so change those separators if running on a non-Windows system.

For example, replace the absolute paths with paths relative to the Lab 1 folder:

```python
from pathlib import Path

dataset_dir = Path("sentiment+labelled+sentences") / "sentiment labelled sentences"
file_paths = [
    dataset_dir / "amazon_cells_labelled.txt",
    dataset_dir / "imdb_labelled.txt",
    dataset_dir / "yelp_labelled.txt",
]
```

The `Path` form works across operating systems if you choose to replace the notebook's existing `file_paths` definitions.

## 10. Conclusion

This lab gave me practical experience with sentiment analysis using labelled review data. I implemented a traditional machine-learning workflow and then explored deep-learning models in a separate notebook. In these saved runs, CNN + LSTM had numerically higher accuracy and F1 than Multinomial Naive Bayes, but the different feature pipelines and evaluation splits mean this is not evidence that neural networks are generally better.

This project was valuable because it helped me understand the full workflow of text classification: data preparation, feature extraction, model training, metric evaluation, and interpretation of results.
