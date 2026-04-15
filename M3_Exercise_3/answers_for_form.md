# M3 Exercise 3 - Suggested form answers

These answers match the uploaded exercise brief about building a Titanic survival classification model with Python.

## Q2. Describe the goal of this exercise in your own words. What are you building and why?
I am building a machine learning classification model to predict if a Titanic passenger survived or not. The goal is to practice loading data, cleaning missing values, encoding categories, training a model, and checking how well it works.

## Q3. What is the target variable?
The target variable is `survived`.

## Q4. Number of rows and columns in dataset?
The dataset has **891 rows** and **15 columns**.

## Q5. List the main features used in your model
The main features I used were: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `class`, `who`, and `alone`.

## Q6. Which columns contained missing values?
The original dataset had missing values mainly in `deck`, `age`, `embarked`, and `embark_town`.

## Q7. Describe your dataset
This is not an image dataset. It is a **tabular passenger dataset** from the Titanic. It has **2 classes**: survived and not survived. There are **891 passenger records**, and the data includes both **numerical** and **categorical** features.

## Q8. How did you upload and label the data?
I loaded the dataset directly in Python using `sns.load_dataset("titanic")`. The labels were already in the dataset, so I did not need to label anything manually. The `survived` column was already the target.

## Q9. Identify feature types
Tick: **Both correctly identified**

Numerical: `age`, `sibsp`, `parch`, `fare`, `pclass`

Categorical: `sex`, `embarked`, `class`, `who`, `alone`

## Q10. Were any columns removed? Why?
Yes. I removed columns like `deck` because it had too many missing values. I also removed columns like `alive` because it gives the same meaning as the target, and `embark_town` because it overlaps with `embarked`.

## Q11. Did you make any preprocessing? If yes, specify
Yes. I filled missing numerical values with the **median**, filled missing categorical values with the **most frequent value**, removed unnecessary columns, and used **one-hot encoding** for categorical features.

## Q12. Why is preprocessing important in machine learning?
Preprocessing is important because machine learning models need clean and consistent data. It helps fix missing values, convert text categories into numbers, and improve model performance.

## Q13. Which model did you use?
Tick: **Logistic Regression**

## Q14. Did you split the dataset into training and testing sets?
Tick: **Yes**

## Q15. What split ratio did you use?
I used **80% for training** and **20% for testing**.

## Q16. What accuracy did your model achieve?
My model achieved **about 81.6% accuracy**.

## Q17. Did you use any of the following evaluation metrics?
Tick:
- **Accuracy**
- **Confusion Matrix**
- **Classification Report**

## Q18. What does the confusion matrix tell you?
The confusion matrix shows how many predictions were correct and where the model made mistakes. In my run, the model predicted many non-survivors correctly, but it still made some mistakes on survivors. It helps me see false positives and false negatives clearly.

## Q19. What were the most important features in your model?
The most important features were mainly **who**, **sex**, **pclass/class**, and **fare**. These features had the strongest effect on survival prediction.

## Q20. What challenges did you face?
The main challenges were handling missing values, choosing useful columns, and converting categorical data into numeric form. Some features were also similar to each other, so I had to be careful when selecting them.

## Q21. How could the model be improved?
The model could be improved by tuning hyperparameters, trying other models like Decision Tree or Random Forest, doing cross-validation, and creating better features.

## Q22. What did you learn from this exercise?
I learned how to load a real dataset, inspect it, clean missing values, encode categorical features, split data into train and test sets, train a classification model, and evaluate it with different metrics.

## Q23. Paste your Python code here OR provide GitHub link
Use this GitHub file link:

https://github.com/Jack-TCN/Code_test_Homework/blob/main/M3_Exercise_3/titanic_classification.py
