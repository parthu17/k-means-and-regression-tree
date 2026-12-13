# K-Means and Regression Tree from Scratch

This project implements two classic machine-learning algorithms using NumPy:

- **K-Means clustering**
- **Decision-tree regression**

It also compares both implementations with scikit-learn on synthetic and real datasets. The goal is to make the algorithms' mechanics visible rather than relying on library implementations.

## Project structure

```text
k-means-regression-tree/
├── ml-from-scratch/
│   ├── kmeans.py
│   ├── regressiontree.py
│   ├── notebooks/
|       ├──demo.ipynb
|       ├──cluster_scatter.png
|       ├──elbow_plot.png
|       └── overfitting.png
│   ├── tests/
│   │   ├── test_kmeans.py
│   │   └── test_tree.py
│   └── requirements.txt
```

## K-Means

K-Means partitions observations into $k$ clusters by minimizing within-cluster squared distance.

### Assignment

Each data point is assigned to the nearest centroid. With data $X$, centroid $c_j$, and Euclidean distance, assignment is:

$$
\text{label}(x_i)=\arg\min_j \lVert x_i-c_j\rVert_2^2
$$

The implementation computes all point-centroid distances and returns the cluster index with the smallest distance for each row.

### Update

After assignment, each centroid is moved to the mean of all points assigned to its cluster:

$$
c_j=\frac{1}{|S_j|}\sum_{x_i\in S_j}x_i
$$

If a cluster receives no points, the implementation keeps its previous centroid.

### Convergence

The algorithm repeats assignment and update until the centroids change by no more than `tol`, or until `max_iter` is reached. The implementation also runs several initializations (`n_init`) and keeps the solution with the smallest inertia:

$$
\text{inertia}=\sum_i \lVert x_i-c_{\text{label}(x_i)}\rVert_2^2
$$

## Regression tree

A regression tree predicts a continuous value by splitting the feature space into progressively smaller regions.

### Variance

Node impurity is measured with population variance:

$$
\operatorname{Var}(y)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\bar y)^2
$$

Lower variance means that the target values in a node are more similar.

### Best split

For every feature, the implementation considers midpoints between distinct sorted values as thresholds. A threshold $t$ separates rows as:

$$
x_{:,f}\leq t \quad\text{and}\quad x_{:,f}>t
$$

### Variance reduction

For a candidate split, weighted child variance is:

$$
V_{child}=\frac{n_L}{n}V(y_L)+\frac{n_R}{n}V(y_R)
$$

Variance reduction is:

$$
\Delta V=V(y)-V_{child}
$$

The implementation selects the feature and threshold with the largest positive variance reduction.

### Recursion and stopping rules

The selected split creates left and right child nodes. Building continues recursively until one of these stopping rules is reached:

- Maximum depth is reached.
- A node has fewer than `min_samples_split` samples.
- The target values in a node have zero variance.
- No split produces a positive variance reduction.
- A proposed split would create an empty child.

### Leaf mean prediction

Every leaf stores the mean target value of its training samples:

$$
\hat y=\frac{1}{n}\sum_{i=1}^{n}y_i
$$

A prediction follows the feature-threshold tests from the root to a leaf and returns that leaf's mean.

## Results

All reported values use `random_state=0` where applicable. The synthetic K-Means data contains three Gaussian clusters, while the Wine and Diabetes experiments use the built-in scikit-learn datasets.

### K-Means comparison

| Implementation | Inertia | Adjusted Rand Index |
|---|---:|---:|
| From-scratch K-Means | 379.0754 | 1.000 |
| scikit-learn K-Means | 379.0754 | 1.000 |

The from-scratch implementation matched scikit-learn exactly on the synthetic three-cluster example.

### Wine scaling experiment

| Data | K-Means adjusted Rand index |
|---|---:|
| Raw Wine features | 0.3711 |
| Standard-scaled Wine features | 0.8975 |

The experiment demonstrates that K-Means is sensitive to feature scale because Euclidean distance is used for assignment.

### Diabetes regression tree

The Diabetes dataset was split into 70% training and 30% test data with `random_state=0`. Both trees used `max_depth=3`.

| Model | Test MAE | Test $R^2$ |
|---|---:|---:|
| From-scratch tree | 51.1103 | 0.1740 |
| scikit-learn tree | 50.4078 | 0.1882 |
| Mean-value baseline | 59.5287 | approximately 0.0000 |

The small differences from scikit-learn can come from implementation details and tie-breaking choices.

### Overfitting versus maximum depth

The plot below shows training and test MAE as `max_depth` increases on the Diabetes experiment.

![MAE by maximum tree depth](notebooks/overfitting.png)

Training MAE decreases as depth increases, while test MAE reaches its lowest value around depth 2 and then generally rises. This illustrates overfitting: a deeper tree fits the training data increasingly closely but generalizes worse.

## Limitations

- Centroid initialization is random, so different initializations can produce different local solutions.
- $k$ must be chosen explicitly; the implementation does not determine the optimal number of clusters.
- Tree splitting is greedy: choosing the best split at the current node does not guarantee a globally optimal tree.
- `best_split` is simple and evaluates every feature-threshold pair, so it is slower than production implementations on large datasets.
- Categorical features are not encoded or handled explicitly; numerical features are required.

## How to run

### 1. Create an environment

From the repository root:

```bash
cd ml-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Run tests

From `ml-from-scratch`:

```bash
PYTHONPATH=. python -m pytest -q
```

### 3. Open the demo notebook

```bash
python -m pip install jupyter
jupyter notebook notebooks/demo.ipynb
```

The notebook includes K-Means clustering, an elbow plot, Wine scaling, Diabetes regression comparison, and the MAE-versus-depth experiment.

### 4. Run a small example

```python
from kmeans import KMeans
from regressiontree import DecisionTreeRegressor

kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
kmeans.fit([[0, 0], [0, 1], [9, 9], [9, 10]])
print(kmeans.centroids)

tree = DecisionTreeRegressor(max_depth=2)
tree.fit([[1], [2], [10], [11]], [5, 6, 20, 21])
print(tree.predict([[1.5], [10.5]]))
```