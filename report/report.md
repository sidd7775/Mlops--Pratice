MLOps Practice Project Report

Dataset

The dataset used in this project is the NYC Taxi Green Trip dataset (January 2021).
It contains information about taxi trips such as trip distance, passenger count, fare amount and total amount.

Data Analysis

Exploratory Data Analysis (EDA) was performed using Python and pandas.
Basic statistics and visualizations were generated to understand the distribution of trip distances and other variables.
The histogram of trip distance shows that most taxi trips are short, while only a small number of trips are long-distance.

Models Trained

Regression Model

A regression model was trained to predict the taxi fare based on selected features such as trip distance and passenger count.

The model was evaluated using Mean Absolute Error (MAE).

MAE measures the average difference between the predicted fare and the actual fare.

Classification Model

A classification model was trained to classify trips into categories based on selected features.

The performance of the classification model was evaluated using accuracy and F1-score.

These metrics measure how well the model correctly predicts the class labels.

Model Performance

The regression model produced an MAE value which represents the average error in predicted taxi fares.

An MAE of around $2 means the predicted taxi fare differs from the true fare by about two dollars on average.
For taxi fare prediction this level of error can be considered acceptable because taxi prices vary depending on traffic conditions, route choices and waiting time.

Randomness and Data Leakage

To ensure reproducibility, a fixed random seed ("random_state=42") was used during the train-test split.
This ensures that the same data split is used each time the model is trained.

Care was taken to avoid data leakage.
Features that directly determine the target variable were not used.
For example, using "fare_amount" to predict "total_amount" would introduce leakage because the two variables are strongly related.

Production Considerations

In a real production system, some features may occasionally be missing or corrupted.
For example, if "trip_distance" or "passenger_count" is unavailable in a live taxi application, the model may fail to generate predictions.

To handle such situations, missing values can be replaced with default values or imputed using statistical techniques.
Another approach is to use a fallback model that requires fewer features so the application continues to function reliably.

Repository

GitHub Repository Link:
https://github.com/sidd7775/Mlops--Practice