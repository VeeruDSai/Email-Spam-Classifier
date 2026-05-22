# Model Evaluation Results

I have evaluated the current Naive Bayes model alongside three other classifiers: Logistic Regression, Random Forest, and Linear SVC. 

## Key Findings
- **Current Model (Naive Bayes) Accuracy**: `94.89%`
- The current model has great recall (`95.51%`) but falls a bit short on precision (`86.73%`) compared to others.
- **Linear SVC** and **Logistic Regression** perform slightly better across the board on this dataset, achieving up to `~98.00%` accuracy.

## Metrics Summary Table

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Naive Bayes (Current)** | **0.9489** | 0.8673 | 0.9550 | 0.9090 |
| **Logistic Regression** | 0.9769 | 0.9552 | 0.9588 | 0.9570 |
| **Random Forest** | 0.9699 | 0.9187 | 0.9737 | 0.9454 |
| **Linear SVC** | 0.9799 | 0.9625 | 0.9625 | 0.9625 |

## Visual Comparisons

````carousel
![Accuracy Comparison](file:///C:/Users/veeru/.gemini/antigravity-ide/brain/83f80a69-1c3e-4d00-bfcf-169bb03261ea/accuracy_comparison.png)
<!-- slide -->
![All Metrics Comparison](file:///C:/Users/veeru/.gemini/antigravity-ide/brain/83f80a69-1c3e-4d00-bfcf-169bb03261ea/all_metrics_comparison.png)
````

> [!TIP]
> If you're looking to optimize the classifier further, swapping the `MultinomialNB` in `src/models/train.py` with `LinearSVC` or `LogisticRegression` could give an immediate `3%` boost in overall accuracy and significantly reduce false positives (higher precision).
