# Laboratory Session 1: Sentiment Analysis Using Machine Learning

## Laboratory Session

**Laboratory number:** 1  
**Title:** Sentiment Analysis Using Machine Learning

## Objective

The main objective of this practical was to build and evaluate a traditional machine-learning sentiment classifier by following the lab sheet: load labelled review data, preprocess and explore the text, create a Bag-of-Words (BOW) representation, train classifiers, evaluate their performance, and test the selected model on new sentences.

A separate deep-learning notebook extends the practical with sequence-based neural models. It is documented as an additional experiment, while the Traditional ML notebook remains the main implementation of the lab-sheet tasks.

## Tasks and Implementation

### Dataset

The notebooks combine three tab-separated datasets of short reviews:

- `amazon_cells_labelled.txt` — Amazon product reviews
- `imdb_labelled.txt` — IMDb movie reviews
- `yelp_labelled.txt` — Yelp restaurant reviews

Each row contains a sentence and a label: `1` for positive sentiment and `0` for negative sentiment. The combined data has 2,748 rows. After checking for missing values and removing 17 duplicate rows, the cleaned dataset contains **2,731 reviews**: **1,376 positive** and **1,355 negative**.

The source files and dataset notes are in [`sentiment+labelled+sentences/`](./sentiment%2Blabelled%2Bsentences/).

### Traditional ML

Main implementation: [`notebooks/Sentiment Analysis - Traditional ML.ipynb`](./notebooks/Sentiment%20Analysis%20-%20Traditional%20ML.ipynb).

#### 1. Download and load the dataset

The notebook loads the three tab-separated files with pandas, names the columns `text` and `label`, and combines the DataFrames.

```python
dataframes = []
for file in file_paths:
    df = pd.read_csv(file, sep="\t", header=None, names=["text", "label"])
    dataframes.append(df)

df = pd.concat(dataframes, ignore_index=True)
```

The notebook checks for missing values and duplicates, removes missing rows and duplicates, and resets the index.

**Files and evidence:** notebook code and outputs; screenshot `Screenshots/Traditional ML/1.1 - Dataset Loading.png`.

![Traditional ML task 1: loading and combining the dataset](Screenshots/Traditional%20ML/1.1%20-%20Dataset%20Loading.png)

#### 2. Preprocess the text

The cleaning function lowercases the reviews, removes punctuation and other non-word characters, collapses repeated whitespace, and trims the result. It stores the cleaned text in `clean_text` and displays it alongside the original text.

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
display(df[["text", "clean_text"]].head())
```

**Files and evidence:** notebook code and original/cleaned text output; screenshot `Screenshots/Traditional ML/2.1 - Data Preprocessing.png`.

![Traditional ML task 2: preprocessing and comparing original with clean text](Screenshots/Traditional%20ML/2.1%20-%20Data%20Preprocessing.png)

#### 3. Explore the text data

The notebook prints one positive and one negative example, then counts the most frequent words in the cleaned positive and negative reviews separately. Common words such as “the”, “and”, “a”, and “is” occur often in both classes, so frequency alone does not determine sentiment.

The saved dataset checks show 17 duplicates before removal and the following cleaned label distribution:

```text
Dataset shape after duplicates: (2731, 2)

1    1376
0    1355
```

**Files and evidence:** notebook code, sentiment examples, word-frequency outputs, and label distribution; screenshot `Screenshots/Traditional ML/3 - Explore text data.png`.

![Traditional ML task 3: positive and negative examples and frequent words](Screenshots/Traditional%20ML/3%20-%20Explore%20text%20data.png)

#### 4. Split the dataset

The Traditional ML notebook uses a stratified 80/20 train-test split with `random_state=42`. Stratification keeps the class proportions similar between the training and test sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The split contains **2,184 training examples** and **547 test examples**.

**Files and evidence:** notebook split code and printed subset sizes; screenshot `Screenshots/Traditional ML/4,5 - Split the dataset & Create stopword List.png`.

![Traditional ML task 4: stratified train-test split](Screenshots/Traditional%20ML/4%2C5%20-%20Split%20the%20dataset%20%26%20Create%20stopword%20List.png)

#### 5. Create a Bag-of-Words representation

The primary feature representation is BOW using scikit-learn's `CountVectorizer`. It converts reviews to numeric token-count features and uses unigrams and bigrams (`ngram_range=(1, 2)`). The notebook creates a custom list from scikit-learn's English stop words while keeping negations such as `not`, `no`, `nor`, and `never`.

The notebook also runs a secondary BOW-versus-TF-IDF representation comparison with Multinomial Naive Bayes.

```python
custom_stopwords = list(
    set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never"}
)

vectorizer = CountVectorizer(
    stop_words=custom_stopwords,
    ngram_range=(1, 2)
)
```

**Files and evidence:** notebook feature-extraction code; screenshot `Screenshots/Traditional ML/6.1 - Compare BOW and TF-IDF.png`.

![Traditional ML task 5: BOW and TF-IDF comparison setup](Screenshots/Traditional%20ML/6.1%20-%20Compare%20BOW%20and%20TF-IDF.png)

#### 6. Train traditional ML models

The notebook puts vectorization and classification into scikit-learn pipelines. It trains five classifiers on the same training split and BOW feature setup:

- Logistic Regression
- Multinomial Naive Bayes
- Complement Naive Bayes
- Linear SVM
- SGD Classifier

```python
pipeline = Pipeline([
    ("vectorizer", CountVectorizer(
        stop_words=custom_stopwords,
        ngram_range=(1, 2)
    )),
    ("classifier", model)
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

**Files and evidence:** notebook pipeline and training code; screenshots `Screenshots/Traditional ML/7 - Create Multiple ML Pipelines.png` and `Screenshots/Traditional ML/8 - Train & Evaluate model performance.png`.

![Traditional ML task 6: creating the model pipelines](Screenshots/Traditional%20ML/7%20-%20Create%20Multiple%20ML%20Pipelines.png)

![Traditional ML task 6: training classifiers](Screenshots/Traditional%20ML/8%20-%20Train%20%26%20Evaluate%20model%20performance.png)

#### 7. Evaluate model performance

The notebook evaluates the five classifiers on the held-out test set using accuracy, precision, recall, and F1 score. Positive sentiment (`1`) is the positive class.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 80.44% | 79.65% | 82.25% | **80.93%** |
| Logistic Regression | **80.62%** | 81.48% | 79.71% | 80.59% |
| Complement Naive Bayes | 79.89% | 80.29% | 79.71% | 80.00% |
| SGD Classifier | 79.34% | 81.23% | 76.81% | 78.96% |
| Linear SVM | 78.43% | 77.82% | 80.07% | 78.93% |

Multinomial Naive Bayes has the highest F1 score (**0.8093**) and is selected as the best model by F1. Logistic Regression has the highest accuracy (**80.62%**).

**Files and evidence:** notebook metric table and best-model output; screenshots `Screenshots/Traditional ML/9 - Compare Multiple ML Models.png` and `Screenshots/Traditional ML/10 - Find the Best Model.png`.

![Traditional ML task 7: classifier metrics](Screenshots/Traditional%20ML/9%20-%20Compare%20Multiple%20ML%20Models.png)

![Traditional ML task 7: best model selected by F1 score](Screenshots/Traditional%20ML/10%20-%20Find%20the%20Best%20Model.png)

#### 8. Test the model with new sentences

The selected model predicts sentiment for four example reviews not included in the held-out test metrics:

| Example | Prediction |
|---|---|
| “The battery life is amazing and the screen is beautiful.” | Positive |
| “Worst food I have ever tasted, absolutely disgusting.” | Negative |
| “The product works perfectly and I am very happy.” | Positive |
| “The service was terrible and the product stopped working.” | Negative |

These predictions demonstrate inference on new text; they are not included in the reported test-set scores.

**Files and evidence:** notebook prediction code and output; screenshot `Screenshots/Traditional ML/13 - Test the Best Model with New Sentences.png`.

![Traditional ML task 8: predictions for new review sentences](Screenshots/Traditional%20ML/13%20-%20Test%20the%20Best%20Model%20with%20New%20Sentences.png)

### Deep Learning

Notebook: [`notebooks/Sentiment Analysis - Deep Learning.ipynb`](./notebooks/Sentiment%20Analysis%20-%20Deep%20Learning.ipynb). This is an extension to the required Traditional ML workflow.

#### Sequence preparation

The deep-learning notebook uses the same cleaned 2,731 reviews but a different stratified split: **1,911 training**, **410 validation**, and **410 test** examples. The validation set is used for model training decisions; the test set is held out for final evaluation.

A Keras `Tokenizer` is fitted on training text only, so validation and test text do not influence tokenizer fitting. It uses an out-of-vocabulary token (`<OOV>`) and a 10,000-word limit. The resulting vocabulary has 4,467 entries. Reviews are mapped to integer token sequences and post-padded or truncated to 100 tokens. The model input is therefore a fixed-length sequence rather than a sparse word-count vector.

#### Neural network architectures

Each model starts with a learned 128-dimensional embedding and ends with a sigmoid output for the binary label. The notebook compares:

| Architecture | Explanation |
|---|---|
| Bidirectional LSTM | Uses LSTM gates to preserve useful sequence context and processes the sequence in both directions. |
| GRU | Uses gated recurrent units to learn sequence context with a simpler recurrent structure than an LSTM. |
| Bidirectional GRU | Processes context in both directions using GRU units. |
| CNN + LSTM | Combines local phrase features from a convolution with sequential context from an LSTM. |
| CNN + GRU | Combines local phrase features from a convolution with sequential context from a GRU. |

For CNN + LSTM, a 1D convolution with 128 filters and kernel size 3 feeds a global max-pooling layer, while a parallel 64-unit LSTM processes the embeddings. The two outputs are concatenated, passed through a 32-unit ReLU dense layer with 0.3 dropout, and classified by the sigmoid output. CNN + GRU uses the same hybrid structure with a GRU sequence branch.

#### Training and threshold selection

The CNN + LSTM model uses the Adam optimizer and binary cross-entropy loss. It trains for up to 15 epochs with batch size 32 and validation data. Early stopping monitors validation loss, stops when improvement stalls, and restores the best weights. `ReduceLROnPlateau` lowers the learning rate when validation loss plateaus.

The notebook searches classification thresholds from 0.30 to 0.70 using validation predictions, selecting the threshold with the best validation accuracy. It then applies that threshold to test predictions. This separates threshold selection from final test evaluation.

**Files and evidence:** notebook architecture/training output; screenshot `Screenshots/Deep Learning/4.1 - Train the CNN + LSTM Hybrid Model.png`.

![Deep Learning evidence: CNN + LSTM architecture and training](Screenshots/Deep%20Learning/4.1%20-%20Train%20the%20CNN%20%2B%20LSTM%20Hybrid%20Model.png)

### Repository files and running the practical

```text
Lab 1 - Sentiment Analysis Using Machine Learning/
├── README.md
├── notebooks/
│   ├── Sentiment Analysis - Traditional ML.ipynb
│   └── Sentiment Analysis - Deep Learning.ipynb
├── Screenshots/
│   ├── Traditional ML/
│   └── Deep Learning/
└── sentiment+labelled+sentences/
    └── sentiment labelled sentences/
```

Install the libraries used by the notebooks, then launch Jupyter from the Lab 1 folder so the relative dataset paths resolve:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow jupyter
jupyter notebook
```

Run the Traditional ML notebook for the lab-sheet activity. Run the Deep Learning notebook separately for the neural-network extension. The Deep Learning notebook uses Windows-style separators in its dataset paths; adjust them when running on a non-Windows system.

## Results and Evidence

### Traditional ML results

The table in Task 7 summarizes the saved evaluation for the Traditional ML experiment. Multinomial Naive Bayes was selected by F1 score (80.93%); Logistic Regression had the highest accuracy (80.62%). The screenshot evidence for each lab-sheet task is embedded in the corresponding task above, and the complete code and outputs are in the Traditional ML notebook.

The notebook also checks the selected pipeline's feature vocabulary: after stop-word removal it contains **14,432 features**. Common words such as `the`, `and`, `is`, and `a` are absent, while terms such as `good`, `terrible`, and `not` remain.

The primary Traditional ML data results are:

| Check | Result |
|---|---:|
| Combined rows before duplicate removal | 2,748 |
| Duplicate rows removed | 17 |
| Cleaned rows | 2,731 |
| Positive / negative labels | 1,376 / 1,355 |
| Training / test rows | 2,184 / 547 |
| Features after stop-word removal | 14,432 |

### Deep-learning results

CNN + LSTM achieved the highest F1 score among the neural models in the saved run:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| CNN + LSTM | **83.66%** | 80.97% | **88.41%** | **84.53%** |
| Bidirectional LSTM | 82.68% | 81.19% | 85.51% | 83.29% |
| CNN + GRU | 82.93% | 83.09% | 83.09% | 83.09% |
| GRU | 80.98% | 84.13% | 76.81% | 80.30% |
| Bidirectional GRU | 80.24% | 81.50% | 78.74% | 80.10% |

The CNN + LSTM class report on the 410 test examples was:

| Sentiment | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| Negative | 87% | 79% | 83% | 203 |
| Positive | 81% | 88% | 85% | 207 |

Selected Deep Learning evidence:

- `Screenshots/Deep Learning/6 - Model comparison.png` — comparison table for the five architectures.
- `Screenshots/Deep Learning/7 - Best model.png` — CNN + LSTM metrics and F1-based selection.

![Deep Learning results: comparison of neural architectures](Screenshots/Deep%20Learning/6%20-%20Model%20comparison.png)

![Deep Learning results: CNN + LSTM selected by F1 score](Screenshots/Deep%20Learning/7%20-%20Best%20model.png)

The Deep Learning notebook also contains a confusion matrix, training/validation accuracy and loss plots, ROC curve, precision-recall curve, and prediction-probability distribution for CNN + LSTM. Further screenshots are available in `Screenshots/Deep Learning/`.

## Observations

- The Traditional ML notebook directly implements the lab-sheet tasks. BOW with unigrams and bigrams is its primary feature representation; TF-IDF is an additional comparison.
- The cleaned dataset is almost balanced, with 1,376 positive and 1,355 negative reviews.
- Multinomial Naive Bayes has the best F1 score among the traditional classifiers, while Logistic Regression has the highest accuracy. Choosing a model using only accuracy would miss this difference.
- Preserving negation terms such as `not` is important because negation can reverse sentiment.
- In the deep-learning test report, positive recall is 88%, while negative recall is 79%; the model is not equally strong on both classes.
- The deep-learning F1 score is higher in this saved run, but its sequence representation and train/validation/test split differ from the Traditional ML experiment. The scores should not be treated as a controlled head-to-head comparison.
- The small labelled dataset and variation in evaluation setup are important limitations when interpreting performance.

## Learning Outcomes

Through this laboratory, I learned how to:

- Load and combine labelled text files with pandas and inspect missing or duplicate data.
- Clean text, create a normalized column, and compare it with the original reviews.
- Explore positive and negative examples and compare their frequent words.
- Use stratified train-test splitting for sentiment classification.
- Convert text into BOW unigram/bigram features and compare them with TF-IDF.
- Build scikit-learn pipelines and compare Logistic Regression, Naive Bayes, SVM, and SGD classifiers.
- Interpret accuracy, precision, recall, and F1 score when evaluating and selecting a model.
- Use a fitted text-classification pipeline to predict sentiment for new sentences.
- Prepare text for neural models with tokenization, out-of-vocabulary handling, embeddings, and fixed-length padding.
- Explain the roles of LSTM, GRU, bidirectional recurrent layers, and convolutional/recurrent hybrid models.
- Apply validation-based early stopping, learning-rate reduction, and threshold selection.
- Interpret class-specific performance and avoid direct model comparisons when experimental splits differ.
