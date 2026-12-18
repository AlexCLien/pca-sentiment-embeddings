# Investigating Sentiment Separation Through PCA

A project originally developed for my Linear Algebra course and later expanded after studying Probability and Statistics.

I implemented Principal Component Analysis (PCA) manually using Python and NumPy to investigate whether the directions of greatest variance in sentence embeddings also distinguish positive and negative movie reviews.

## Methodology

- Sample 500 labeled movie reviews from the IMDb dataset.
- Generate 384-dimensional embeddings using `all-MiniLM-L6-v2`.
- Implement PCA through mean-centering, covariance calculation, and eigendecomposition.
- Validate the implementation against scikit-learn.
- Analyze explained variance and sentiment-group differences using Cohen's d.

## Key Findings

The first two principal components explained approximately **6.95%** of the total variance and showed substantial overlap between sentiment groups.

PC5 showed the largest observed absolute Cohen's d (**0.700**) despite explaining only **2.43%** of the variance.

This illustrates that components explaining more variance do not necessarily show greater sentiment-group separation. These findings are exploratory and based on a sample of 500 reviews.

## Results

![PCA projection of PC1 and PC2](figures/01_pc1_vs_pc2.png)

![Explained variance versus Cohen's d](figures/05_variance_vs_cohens_d.png)

Additional visualizations are available in the [`figures/`](figures/) directory.

## Full Report

[Read the full PCA experiment report](report/PCA_Sentiment_Analysis_Report.pdf)

## Tools and Dataset

**Python, NumPy, pandas, scikit-learn, Matplotlib, Sentence Transformers**

Dataset: [IMDb Dataset (Sentiment Analysis) in CSV Format](https://www.kaggle.com/datasets/columbine/imdb-dataset-sentiment-analysis-in-csv-format)
