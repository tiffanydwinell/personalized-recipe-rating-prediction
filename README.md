## Overview
Here, I use Bayesian linear regression (a factorization machine with rank 0) to predict users' future recipe ratings on a scale from 1-5. Accurate rating predictions could support personalized recipe recommendations and improve content discovery.

## Data
The raw dataset contains 230K+ recipes and 1.1M+ recipe reviews from Food.com spanning 2000-2018. The data were scraped by Majumder et al. (2019) and can be found [here](https://doi.org/10.34740/kaggle/dsv/783630).

## Methodology
To minimize data leakage and assess model generalizability, I...
1. Split train/validation/test sets chronologically (80/10/10)
2. Transformed variables based on their distribution in the train set
3. Adjusted the model using validation set performance
4. Compared models using the same set of random seeds

**Rows/columns dropped:**
* The ```review``` column because it leaks the target
* Rows with a rating of 0, as these indicated no rating
* Rows if the review was dated before the recipe submission, which I considered invalid

**Features engineering and preprocessing**
* One-hot encoded single-label categorical features
* Multi-hot encoded multi-label categorical features
* Used TF-IDF for text features (top 1000 terms)
* Scaled numeric features
* Capped at 99th percentile and log-transformed right-skewed numeric features
* Added a user history block based on prior recipes a user rated

I also tuned hyperparameters and engineered additional user history features based on validation MSE results.

## Findings
| Model | Test MSE |
|---|---:|
| Global mean baseline | 1.0075 |
| User-item bias baseline | 0.9631 |
| Final Bayesian regression model | **0.9483** |

The final model reduced MSE by 0.059 (5.9%) relative to the always-predict-mean baseline and by 0.015 (1.5%) relative to the user-item bias baseline. Although the model outperformed both baselines, the gains over the bias-only baseline were small.

### Unique characteristics of the test set:
Test MSE was much higher than validation MSE for both the final and baseline models. Further investigation revealed distinct characteristics of the test set (a later period of the dataset, approximately 2015-2018). Compared to prior years, the test set had greater variance, lower recipe ratings on average, a substantial drop in review volume, and less active users coupled with greater proportion of cold-start users.

<img src="https://raw.githubusercontent.com/tiffanydwinell/personalized-recipe-rating-prediction/main/figures/val_mse_by_user_history.svg" width="500">
<img src="https://raw.githubusercontent.com/tiffanydwinell/personalized-recipe-rating-prediction/main/figures/cold_start_by_year.svg" width="800">
<img src="https://raw.githubusercontent.com/tiffanydwinell/personalized-recipe-rating-prediction/main/figures/rating_by_user_status.svg" width="800">

## Interpretation
Since the model only showed small gains over the bias-only model, user and recipe biases account for most of the model's improvement over the mean baseline.

### Possible explanation for higher test MSE:
Returning users tended to give higher ratings than new users, potentially explaining the decline in average ratings as user composition shifted. Less active users may be more motivated to review recipes following negative experiences, as they are less invested in the community. Additionally, the growing proportion of unseen users may have reduced the predictive power of user and recipe biases learned primarily during the peak activity years of 2006-2010.

## Limitations
The rating distribution was heavily left-skewed (76% of train ratings were a 5), limiting the model's ability to learn patterns associated with lower ratings. Moreover, this is a sparse dataset, providing fewer opportunities to learn personalized preferences. The test period also displays different characteristics compared to prior years, making it harder to predict ratings during this period. Finally, the study was limited to a single model family and chronological split. Future work could explore whether nonlinear models and rolling-window validation increase predictive accuracy for the test period.

## Reproducing the Analysis
1. Install the required Python libraries using ```pip install -r requirements.txt```.
2. Open and run the Jupyter notebook sequentially to reproduce the analysis and visualizations.
