# Car Evaluation Expert System
# Algorithm 1: Forward Chaining
# Algorithm 2: Backward Chaining
# Dataset: car.data (UCI Car Evaluation)
# The approach (dataset, two chaining methods, metrics) was planned by me Claude (Anthropic) was used to debug and test this code.
# Class style is taken from the Session 4 slides.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix, classification_report


# ----------------------------------------------------------------------
# Step 1: Import the dataset
# ----------------------------------------------------------------------
columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
data = pd.read_csv("car.data", names=columns, dtype=str)

print("Number of cars:", len(data))
print(data["class"].value_counts())

# ----------------------------------------------------------------------
# Step 2: Features and train-test split
# ----------------------------------------------------------------------
# No model is trained. Train part (80%) was used to write the rules.
# Test part (20%) is used to check the two algorithms.
X = data[["buying", "maint", "doors", "persons", "lug_boot", "safety"]]
y = data["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training cars:", len(X_train))
print("Test cars:", len(X_test))

# ----------------------------------------------------------------------
# Step 3: Knowledge base (if-then rules)
# ----------------------------------------------------------------------
# "if" = values the car must have, "then" = new fact.
# "price" and "tech" are not in the dataset. The rules make them.
rules = [
    # Rules 1-2: reject unsafe cars and 2 seat cars
    {"if": {"safety": ["low"]}, "then": ("class", "unacc")},
    {"if": {"persons": ["2"]}, "then": ("class", "unacc")},

    # Rules 3-11: price from buying and maint
    {"if": {"buying": ["vhigh"], "maint": ["vhigh", "high"]}, "then": ("price", "vhigh")},
    {"if": {"buying": ["high"], "maint": ["vhigh"]}, "then": ("price", "vhigh")},
    {"if": {"buying": ["vhigh"], "maint": ["med", "low"]}, "then": ("price", "high")},
    {"if": {"buying": ["high"], "maint": ["high", "med", "low"]}, "then": ("price", "high")},
    {"if": {"buying": ["med", "low"], "maint": ["vhigh"]}, "then": ("price", "high")},
    {"if": {"buying": ["med"], "maint": ["high", "med"]}, "then": ("price", "medium")},
    {"if": {"buying": ["low"], "maint": ["high"]}, "then": ("price", "medium")},
    {"if": {"buying": ["low"], "maint": ["med", "low"]}, "then": ("price", "low")},
    {"if": {"buying": ["med"], "maint": ["low"]}, "then": ("price", "low")},

    # Rules 12-15: tech from safety and boot size
    {"if": {"safety": ["high"], "lug_boot": ["big"]}, "then": ("tech", "excellent")},
    {"if": {"safety": ["high"], "lug_boot": ["med", "small"]}, "then": ("tech", "good")},
    {"if": {"safety": ["med"], "lug_boot": ["big", "med"]}, "then": ("tech", "good")},
    {"if": {"safety": ["med"], "lug_boot": ["small"]}, "then": ("tech", "poor")},

    # Rules 16-21: class from price and tech
    {"if": {"price": ["vhigh"]}, "then": ("class", "unacc")},
    {"if": {"tech": ["poor"]}, "then": ("class", "unacc")},
    {"if": {"price": ["low", "medium"], "tech": ["excellent"]}, "then": ("class", "vgood")},
    {"if": {"price": ["low"], "tech": ["good"]}, "then": ("class", "good")},
    {"if": {"price": ["medium"], "tech": ["good"]}, "then": ("class", "acc")},
    {"if": {"price": ["high"], "tech": ["excellent", "good"]}, "then": ("class", "acc")},
]

print("Number of rules in the knowledge base:", len(rules))


# ----------------------------------------------------------------------
# Algorithm 1: Forward Chaining
# ----------------------------------------------------------------------
# Starts from the car facts and applies rules until a class is found.
class ForwardChainingAI:
    def __init__(self, rules):
        self.rules = rules
        self.rules_checked = 0

    def rule_matches(self, rule, facts):
        for attribute in rule["if"]:
            if attribute not in facts:
                return False
            if facts[attribute] not in rule["if"][attribute]:
                return False
        return True

    def classify(self, car):
        facts = dict(car)
        new_fact_added = True
        while new_fact_added:
            new_fact_added = False
            for rule in self.rules:
                attribute, value = rule["then"]
                # skip if fact is already known
                if attribute in facts:
                    continue
                self.rules_checked += 1
                if self.rule_matches(rule, facts):
                    facts[attribute] = value
                    new_fact_added = True
                    if attribute == "class":
                        return value
        # no rule matched
        return "unacc"


# ----------------------------------------------------------------------
# Algorithm 2: Backward Chaining
# ----------------------------------------------------------------------
# Starts from a class (goal) and checks if the car facts support it.
class BackwardChainingAI:
    def __init__(self, rules, goals):
        self.rules = rules
        self.goals = goals
        self.rules_checked = 0

    def prove(self, facts, attribute, value):
        # car feature, compare directly
        if attribute in facts:
            return facts[attribute] == value

        # find rules that give this fact
        for rule in self.rules:
            if rule["then"] == (attribute, value):
                self.rules_checked += 1
                rule_proved = True
                for condition in rule["if"]:
                    condition_proved = False
                    for allowed_value in rule["if"][condition]:
                        if self.prove(facts, condition, allowed_value):
                            condition_proved = True
                            break
                    if not condition_proved:
                        rule_proved = False
                        break
                if rule_proved:
                    return True
        return False

    def classify(self, car):
        facts = dict(car)
        for goal in self.goals:
            if self.prove(facts, "class", goal):
                return goal
        # no goal proved
        return "unacc"


# ----------------------------------------------------------------------
# Step 4: Run both algorithms on the test set
# ----------------------------------------------------------------------
def run_system(ai, cars):
    predictions = []
    for index, row in cars.iterrows():
        predictions.append(ai.classify(row.to_dict()))
    return predictions


labels = ["unacc", "acc", "good", "vgood"]

forward_ai = ForwardChainingAI(rules)
forward_predictions = run_system(forward_ai, X_test)

# goals: most common class first
backward_ai = BackwardChainingAI(rules, ["unacc", "acc", "good", "vgood"])
backward_predictions = run_system(backward_ai, X_test)

# same again with goals in reverse order
backward_reversed_ai = BackwardChainingAI(rules, ["vgood", "good", "acc", "unacc"])
backward_reversed_predictions = run_system(backward_reversed_ai, X_test)


# ----------------------------------------------------------------------
# Step 5: Evaluation
# ----------------------------------------------------------------------
def show_results(name, ai, predictions):
    print()
    print("=====", name, "=====")
    print("Accuracy :", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, labels=labels,
                                              average="macro", zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, predictions, labels=labels,
                                           average="macro", zero_division=0), 4))
    print("F1-score :", round(f1_score(y_test, predictions, labels=labels,
                                       average="macro", zero_division=0), 4))
    print("Rules checked in total  :", ai.rules_checked)
    print("Rules checked per car   :", round(ai.rules_checked / len(X_test), 2))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels),
                       index=labels, columns=labels))
    print(classification_report(y_test, predictions, labels=labels, zero_division=0))


show_results("Forward Chaining", forward_ai, forward_predictions)
show_results("Backward Chaining", backward_ai, backward_predictions)
show_results("Backward Chaining (goals reversed)", backward_reversed_ai,
             backward_reversed_predictions)

# do both algorithms give the same answer?
same = 0
for i in range(len(forward_predictions)):
    if forward_predictions[i] == backward_predictions[i]:
        same += 1
print("Cars where forward and backward chaining agree:", same, "out of", len(X_test))

# rules checked for each class
print()
print("Average rules checked per car for each actual class:")
for label in labels:
    cars = X_test[y_test == label]
    forward_counter = ForwardChainingAI(rules)
    backward_counter = BackwardChainingAI(rules, ["unacc", "acc", "good", "vgood"])
    run_system(forward_counter, cars)
    run_system(backward_counter, cars)
    print(label, "| cars:", len(cars),
          "| forward:", round(forward_counter.rules_checked / len(cars), 2),
          "| backward:", round(backward_counter.rules_checked / len(cars), 2))
print()

# accuracy on the train part
train_predictions = run_system(ForwardChainingAI(rules), X_train)
print("Forward chaining accuracy on the training part:",
      round(accuracy_score(y_train, train_predictions), 4))


# ----------------------------------------------------------------------
# Step 6: Charts
# ----------------------------------------------------------------------
def plot_confusion_matrix(predictions, title, filename):
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.title(title)
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i][j] > matrix.max() / 2:
                colour = "white"
            else:
                colour = "black"
            plt.text(j, i, matrix[i][j], ha="center", va="center", color=colour)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


plot_confusion_matrix(forward_predictions, "Forward Chaining", "confusion_forward.png")
plot_confusion_matrix(backward_predictions, "Backward Chaining", "confusion_backward.png")
plot_confusion_matrix(backward_reversed_predictions, "Backward Chaining (goals reversed)",
                      "confusion_backward_reversed.png")

names = ["Forward", "Backward", "Backward\n(goals reversed)"]
checks = [forward_ai.rules_checked / len(X_test),
          backward_ai.rules_checked / len(X_test),
          backward_reversed_ai.rules_checked / len(X_test)]
plt.figure(figsize=(5, 4))
plt.bar(names, checks, color=["steelblue", "darkorange", "grey"])
plt.ylabel("Average rules checked per car")
plt.title("Rules checked by each method")
for i in range(len(checks)):
    plt.text(i, checks[i], round(checks[i], 2), ha="center", va="bottom")
plt.tight_layout()
plt.savefig("rules_checked.png", dpi=200)
plt.close()

print("Charts saved.")
