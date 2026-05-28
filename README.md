# Exam Question Trend Analysis Using Find-S Algorithm

## Project Overview

This project analyzes VTU AI & ML question paper trends and predicts whether a question/topic is **IMPORTANT** or **NOT IMPORTANT** using the Find-S learning algorithm.

The application is built with Python and Streamlit to provide a beginner-friendly interface for dataset exploration, hypothesis generation, prediction, and analytics.

## Features

- Load and display a realistic VTU AI & ML question trend dataset
- Implement the Find-S algorithm from scratch
- Generate the final hypothesis from positive examples
- Predict question importance with an interactive UI
- Show dataset filters and download option
- Visualize trends with charts and insights
- Provide VTU-oriented styling and exam-focused analysis

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Installation

1. Clone or download the project folder.
2. Open the folder in VS Code.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the App

Run the Streamlit application with:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal to access the app.

## Project Structure

```
ExamQuestionTrendAnalysis/
├── app.py
├── finds.py
├── dataset.csv
├── requirements.txt
└── README.md
```

## Dataset Details

The dataset contains approximately 45 rows of VTU AI & ML question trend examples, with columns:
- `Module`
- `Topic`
- `Marks`
- `Repeated`
- `Frequent`
- `Difficulty`
- `Important`

The dataset is built to reflect real exam pattern behavior: repeated 10-mark questions tend to be important.

## Future Enhancements

- Add model evaluation metrics such as precision and recall
- Support user-uploaded datasets for custom analysis
- Add more advanced ML methods like decision trees or Naive Bayes
- Include a dashboard for year-wise or semester-wise exam analysis

## Screenshots

- Screenshot of dataset viewer
- Screenshot of hypothesis section
- Screenshot of prediction flow
- Screenshot of trend analytics

> Replace these placeholders with actual screenshots once the app is running.
