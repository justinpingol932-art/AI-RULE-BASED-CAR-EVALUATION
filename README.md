# Rule-Based AI on the Car Evaluation Dataset

Two rule-based AI algorithms that classify car acceptability (unacc, acc, good, vgood) using the Car Evaluation dataset (Bohanec, UCI Machine Learning Repository).

## Files (in the `AI - ASSESSMENT` folder)
- `car_evaluation.csv`: the dataset (1,728 rows, 6 attributes, no header row)
- `explore.py`: loads the data and checks shape, class counts, missing values and duplicates
- `crosstabs.py`: shows how each attribute relates to the class
- `algorithm_a.py`: Algorithm A, ordered if-then rules
- `algorithm_b.py`: Algorithm B, weighted scoring rules
- `experiment.py`: runs both algorithms, then saves the results and charts
- `results_summary.csv`, `results.txt`, `predictions.csv`, `confusion_matrices.png`: experiment outputs

## How to run
1. Install Python 3 and the libraries: `pip install pandas numpy matplotlib scikit-learn`
2. Put `car_evaluation.csv` in the same folder as the scripts.
3. Run `python experiment.py`

## AI tools
Parts of the code were developed with help from Claude (Anthropic). Each file says so in a comment at the top.
