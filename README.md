This was my final project for CSC-321: Data Mining and Machine Learning with Prof. Nick Webb at Union College. I have included it as a short demonstration of my approach to machine learning experiments. I chose the dataset, designed and implemented the experiments, and evaluated the results.

## The question

How few features does breast tumor diagnosis need?

Street, Wolberg and Mangasarian (1992) demonstrated that breast tumors could be diagnosed from digitized images of fine needle aspirates. Their best classifier was a single separating plane over three of the thirty available features (mean texture, worst area and worst smoothness), with 97% accuracy under ten-fold cross-validation.

I ask whether a statistics-driven selection process arrives at the same three features, and how much accuracy is lost by using three features in place of all thirty.

## Data

- 569 samples: 212 malignant and 357 benign.
- 30 numeric features describing the cell nuclei in each image: ten measurements of size, shape and texture, each reported as a mean, a standard error and a largest ("worst") value.
- Loaded directly from the UCI Machine Learning Repository when the notebook runs.

## Method

1. Hold out 20% of the data as a test set.
2. Compare logistic regression on all features, the ten mean features and the ten largest-value features, using stratified 10-fold cross-validation and a ZeroR baseline. Features are standardized before logistic regression, using the training data only.
3. Remove redundant features using their correlations with each other and with the diagnosis.
4. Rank the remaining features with a gradient boosting classifier and keep the top three.
5. Check each reduction step with a paired significance test on the fold accuracies (repeated measures ANOVA or paired t-test).
6. Evaluate the final models on held-out test sets over ten rounds: the original split, then nine new stratified 80/20 splits. Compare their accuracies with corrected resampled t-tests (Nadeau and Bengio, 2003).

## Results

The selection process keeps the largest values of radius, texture and concave points: one
feature for size, one for texture and one for contour irregularity.

| Features | 10-fold CV accuracy | Test accuracy (114 samples, mean of 10 rounds) |
|---|---|---|
| All 30 | 96.7% | 97.5% |
| The 10 largest-value features | 97.1% | 97.8% |
| Radius, texture and concave points (largest values) | 96.5% | 96.1% |
| ZeroR baseline | 59.1% | 64.6% |

The full analysis, figures and discussion are in
[breast_cancer_feature_selection.ipynb](breast_cancer_feature_selection.ipynb).

## Running it

Requires Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook breast_cancer_feature_selection.ipynb
```

It also runs unchanged in Google Colab.

## References

- Street, W. N., Wolberg, W. H. and Mangasarian, O. L. (1992). Nuclear feature extraction for
  breast tumor diagnosis. Computer Sciences Technical Report #1131, University of
  Wisconsin-Madison. https://minds.wisconsin.edu/handle/1793/59692
- Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin
  (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- Giaquinto, A. N. et al. (2024). Breast cancer statistics 2024. *CA: A Cancer Journal for
  Clinicians*, 74(6), 477–495. https://doi.org/10.3322/caac.21863
- Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine
  Learning*, 52, 239–281. https://doi.org/10.1023/A:1024068626366
