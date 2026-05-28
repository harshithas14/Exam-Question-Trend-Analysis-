import pandas as pd


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the VTU AI & ML question trend dataset from CSV."""
    return pd.read_csv(csv_path)


def learn_find_s(dataframe: pd.DataFrame, target_column: str = "Important") -> dict:
    """Learn the Find-S hypothesis from the positive examples in the dataset.

    The Find-S algorithm initializes the most specific hypothesis and
    generalizes it only based on positive examples.
    """
    # Select only positive examples
    positive_examples = dataframe[dataframe[target_column] == "Yes"]

    if positive_examples.empty:
        return {}

    # Start hypothesis with the first positive example values
    hypothesis = {
        "Module": None,
        "Marks": None,
        "Repeated": None,
        "Frequent": None,
        "Difficulty": None,
    }

    first_positive = positive_examples.iloc[0]
    for attribute in hypothesis:
        hypothesis[attribute] = first_positive[attribute]

    # Generalize hypothesis with other positive examples
    for _, example in positive_examples.iterrows():
        for attribute in hypothesis:
            if hypothesis[attribute] != example[attribute]:
                hypothesis[attribute] = "?"

    return hypothesis


def predict_find_s(hypothesis: dict, example: dict) -> str:
    """Predict whether an example is important using the Find-S hypothesis."""
    if not hypothesis:
        return "Unknown"

    for attribute, value in example.items():
        if hypothesis.get(attribute) != "?" and hypothesis.get(attribute) != value:
            return "Not Important"
    return "Important"


def hypothesis_to_string(hypothesis: dict) -> str:
    """Format the Find-S hypothesis into a readable string."""
    return ", ".join(
        f"{attr}={val}" for attr, val in hypothesis.items()
    )
