# Movie Genre Classification

A machine learning model that predicts a movie's genre from its plot summary.

## Dataset
IMDb genre classification dataset provided by CodSoft (train_data.txt, test_data.txt, test_data_solution.txt). Not included in this repository because of its size. Place the files in a `data/` folder to run the project.

## Approach
1. Text cleaning (lowercase, remove punctuation and numbers)
2. TF-IDF vectorization (unigrams and bigrams, stop words removed, 50,000 features)
3. Models compared on a validation split: Naive Bayes, Logistic Regression, Linear SVM
4. Linear SVM (performing on par with Logistic Regression) trained on the full training set and evaluated on the test set

## Results
| Model | Validation Accuracy |
|-------|---------------------|
| Naive Bayes | 46.97% |
| Logistic Regression | 57.86% |
| Linear SVM | 57.83% |

Final test accuracy (Linear SVM): **58.64%**

The dataset has many genres and is heavily imbalanced. Common genres such as drama, comedy and documentary are predicted well (documentary F1 is about 0.76), while rare genres such as biography are predicted poorly.

## How to run
pip install -r requirements.txt
python movie_genre.py