# Car Evaluation Expert System

This is my code for Assessment 1 (Rule-based AI Experiments).

I made a rule-based system that checks a car and says if it is unacc, acc,
good or vgood. I wrote 21 if-then rules and used them with two methods:

- Forward chaining
- Backward chaining

There is no machine learning in this project. All rules are written by hand.

## Files

- `car_expert_system.py` - the main code
- `car.data` - the dataset (Car Evaluation from UCI)
- `results_output.txt` - the output I got when I ran the code
- `confusion_forward.png`, `confusion_backward.png`,
  `confusion_backward_reversed.png` - confusion matrices
- `rules_checked.png` - chart of rules checked by each method

## How to run

Install the libraries first:

```
pip install pandas scikit-learn matplotlib
```

Then run:

```
python car_expert_system.py
```

It prints the results and saves the charts in the same folder.

## Results

Tested on 346 cars (20% of the data).

| Method | Accuracy | F1-score | Rules checked per car |
| --- | --- | --- | --- |
| Forward chaining | 92.77% | 0.812 | 6.62 |
| Backward chaining | 92.77% | 0.812 | 6.14 |
| Backward chaining (goals reversed) | 76.59% | 0.656 | 15.92 |

Both methods give the same answers. Backward chaining checks a few less rules.
When I reversed the goal order in backward chaining the accuracy went down.

## Dataset

Bohanec, M. (1988) Car Evaluation. UCI Machine Learning Repository.
https://doi.org/10.24432/C5JP48

## AI use

The approach (dataset, forward and backward chaining, metrics) was planned by
me. I used Claude (Anthropic) to debug and test the code. This is allowed in
the assessment brief and it is also written at the top of the code file.
