# Logistic Regression from Scratch

This project implements **logistic regression** from the ground up using **Python** and **NumPy**, without relying on machine learning libraries such as scikit-learn or TensorFlow. The goal is to understand the underlying math and logic behind model training, cost computation, and gradient descent.

---

## 📘 Overview

Logistic regression is a supervised learning algorithm used for **binary classification**.
Given features `X` and labels `y`, the model learns parameters `w` and `b` that minimize the **logistic loss function** using gradient descent.

In this project, you’ll find:

* Step-by-step implementation of the sigmoid function, cost computation, and gradient calculation
* Gradient descent optimization
* Model prediction and visualization of decision boundaries
* Comparison between logistic and linear regression

---

## 🧩 Project Structure

```
logistic_regression/
├── logistic_regression.ipynb   # Main notebook
└── README.md                   # Project documentation
```

---

## 🧠 Key Functions

| Function                                                                                 | Description                                            |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `sigmoid(z)`                                                                             | Computes the sigmoid activation function               |
| `compute_cost(X, y, w, b)`                                                               | Calculates the average logistic loss over all examples |
| `compute_gradient(X, y, w, b)`                                                           | Computes partial derivatives w.r.t. weights and bias   |
| `gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters)` | Iteratively updates parameters using gradients         |
| `predict(X, w, b)`                                                                       | Predicts class labels (0 or 1) using the trained model |

---

## ⚙️ How It Works

1. **Forward Propagation:**
   Compute the linear combination of inputs and parameters
   [
   z^{(i)} = w \cdot x^{(i)} + b
   ]

2. **Activation (Sigmoid):**
   [
   f_{w,b}(x^{(i)}) = \frac{1}{1 + e^{-z^{(i)}}}
   ]

3. **Cost Function:**
   [
   J(w,b) = -\frac{1}{m} \sum_{i=1}^{m} \Big[y^{(i)} \log(f_{w,b}(x^{(i)})) + (1 - y^{(i)}) \log(1 - f_{w,b}(x^{(i)}))\Big]
   ]

4. **Gradient Descent:**
   Update weights and bias iteratively to minimize cost.

---

## 📊 Results

* The model learns a decision boundary that separates two classes.
* Cost decreases smoothly with each iteration.
* Accuracy typically exceeds **90%** on the sample dataset.

---

## 🚀 Running the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/logistic_regression_from_scratch.git
   cd logistic_regression_from_scratch
   ```

2. Install dependencies:

   ```bash
   pip install numpy matplotlib
   ```

3. Run the Jupyter notebook:

   ```bash
   jupyter notebook logistic_regression.ipynb
   ```

---

## 🧮 Example Output

* **Cost after 100 iterations:** ~0.693
* **Final Decision Boundary:**
  ![Decision Boundary](images/decision_boundary.png)

---

## 💡 Concepts Reinforced

* Vectorization in NumPy
* Logistic regression fundamentals
* Gradient descent mechanics
* Difference between linear and logistic regression

---

## 🧰 Technologies Used

* **Python 3**
* **NumPy**
* **Matplotlib**
* **Jupyter Notebook**

---

## 📚 Acknowledgments

This implementation was inspired by the [DeepLearning.AI Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) on Coursera, taught by Andrew Ng.

---

**Author:** Rohith Kumar
**License:** MIT
**Date:** 2025
