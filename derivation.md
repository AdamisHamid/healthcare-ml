# Derivation

## Part 1: Linear Regression

### Model

$$\hat{y}_i = b_0 + b_1 x_i$$

### Cost Function

Mean squared error over $n$ data points:

$$J(b_0, b_1) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - (b_0 + b_1 x_i)\right)^2$$

### Deriving $`\frac{\partial J}{\partial b_0}`$

Let $`u_i = y_i - (b_0 + b_1 x_i)`$, so each term in the sum is $`u_i^2`$.

Apply the chain rule to differentiate the outer function:

$$\frac{\partial}{\partial b_0}(u_i^2) = 2u_i \cdot \frac{\partial u_i}{\partial b_0}$$

Differentiate the inner function $`u_i = y_i - b_0 - b_1 x_i`$ with respect to $`b_0`$. Since $`y_i`$ and $`b_1 x_i`$ don't depend on $`b_0`$:

$$\frac{\partial u_i}{\partial b_0} = -1$$

Combine:

$$\frac{\partial}{\partial b_0}(u_i^2) = 2u_i \cdot (-1) = -2\left(y_i - (b_0 + b_1 x_i)\right)$$

Sum over all $n$ points and divide by $n$:

$$\frac{\partial J}{\partial b_0} = -\frac{2}{n}\sum_{i=1}^{n}\left(y_i - (b_0 + b_1 x_i)\right)$$

### Deriving $`\frac{\partial J}{\partial b_1}`$

Same setup, but differentiate the inner function with respect to $`b_1`$ instead:

$$\frac{\partial u_i}{\partial b_1} = -x_i$$

Combine:

$$\frac{\partial}{\partial b_1}(u_i^2) = 2u_i \cdot (-x_i) = -2x_i\left(y_i - (b_0 + b_1 x_i)\right)$$

Sum and divide by $n$:

$$\frac{\partial J}{\partial b_1} = -\frac{2}{n}\sum_{i=1}^{n} x_i\left(y_i - (b_0 + b_1 x_i)\right)$$

### Gradient Descent Update Rule

Using a learning rate $`\alpha`$, at each epoch:

$$b_0 \leftarrow b_0 - \alpha \frac{\partial J}{\partial b_0}$$

$$b_1 \leftarrow b_1 - \alpha \frac{\partial J}{\partial b_1}$$

### Implementation Notes

- Initial values: $`b_0 = 0`$, $`b_1 = 0`$
- Learning rate: $`\alpha = 0.01`$
- Epochs: 1000
- The error term $`(y_i - \hat{y}_i)`$ must be computed as actual minus predicted, matching the sign convention used throughout this derivation. Using the opposite convention without also flipping the sign in the update rule would send gradient descent in the wrong direction.

---

## Part 2: Logistic Regression

### Model

$$z_i = b_0 + b_1 x_i$$

$$\hat{y}_i = \sigma(z_i) = \frac{1}{1+e^{-z_i}}$$

### Cost Function

Cross-entropy loss over $n$ data points:

$$J(b_0, b_1) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

### The Sigmoid Derivative

Write $`\sigma(z) = (1+e^{-z})^{-1}`$. Using the chain rule:

$$\sigma'(z) = -1 \cdot (1+e^{-z})^{-2} \cdot \frac{d}{dz}(1+e^{-z})$$

Since $`\frac{d}{dz}(1+e^{-z}) = -e^{-z}`$:

$$\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2}$$

Rearranging $`\sigma(z) = \frac{1}{1+e^{-z}}`$ gives $`e^{-z} = \frac{1}{\sigma(z)} - 1`$. Substituting this in and simplifying:

$$\sigma'(z) = \sigma(z)(1-\sigma(z))$$

Since $`\hat{y}_i = \sigma(z_i)`$, this means:

$$\frac{\partial \hat{y}_i}{\partial z_i} = \hat{y}_i(1-\hat{y}_i)$$

### Deriving $`\frac{\partial J}{\partial \hat{y}_i}`$

Let $`u_i = y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)`$.

$$J = -\frac{1}{n}\sum_{i=1}^n u_i$$

Differentiating $`u_i`$ with respect to $`\hat{y}_i`$:

$$\frac{\partial u_i}{\partial \hat{y}_i} = \frac{y_i}{\hat{y}_i} - \frac{1-y_i}{1-\hat{y}_i}$$

Since only the $i$-th term in the sum depends on $`\hat{y}_i`$, every other term's derivative with respect to $`\hat{y}_i`$ is zero, so:

$$\frac{\partial J}{\partial \hat{y}_i} = -\frac{1}{n}\left(\frac{y_i}{\hat{y}_i} - \frac{1-y_i}{1-\hat{y}_i}\right)$$

### Deriving $`\frac{\partial z_i}{\partial b_0}`$ and $`\frac{\partial z_i}{\partial b_1}`$

Since $`z_i = b_0 + b_1 x_i`$:

$$\frac{\partial z_i}{\partial b_0} = 1, \qquad \frac{\partial z_i}{\partial b_1} = x_i$$

### Combining the Chain Rule

$`b_0`$ and $`b_1`$ appear in every $`z_i`$, so a change in either one affects the loss through all $n$ data points. The chain rule therefore has to sum over $i$:

$$\frac{\partial J}{\partial b_0} = \sum_{i=1}^{n} \frac{\partial J}{\partial \hat{y}_i} \cdot \frac{\partial \hat{y}_i}{\partial z_i} \cdot \frac{\partial z_i}{\partial b_0}$$

$$\frac{\partial J}{\partial b_1} = \sum_{i=1}^{n} \frac{\partial J}{\partial \hat{y}_i} \cdot \frac{\partial \hat{y}_i}{\partial z_i} \cdot \frac{\partial z_i}{\partial b_1}$$

The first two factors combine into a single term. Multiplying $`\frac{\partial J}{\partial \hat{y}_i}`$ by $`\hat{y}_i(1-\hat{y}_i)`$, the denominators cancel:

$$\frac{\partial J}{\partial z_i} = \frac{\partial J}{\partial \hat{y}_i} \cdot \frac{\partial \hat{y}_i}{\partial z_i} = -\frac{1}{n}\left(y_i(1-\hat{y}_i) - (1-y_i)\hat{y}_i\right) = \frac{1}{n}(\hat{y}_i - y_i)$$

Substituting this and $`\frac{\partial z_i}{\partial b_0} = 1`$, $`\frac{\partial z_i}{\partial b_1} = x_i`$ gives:

$$\frac{\partial J}{\partial b_0} = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)$$

$$\frac{\partial J}{\partial b_1} = \frac{1}{n}\sum_{i=1}^{n} x_i(\hat{y}_i - y_i)$$

### Gradient Descent Update Rule

$$b_0 \leftarrow b_0 - \alpha \frac{\partial J}{\partial b_0}$$

$$b_1 \leftarrow b_1 - \alpha \frac{\partial J}{\partial b_1}$$

### Implementation Notes

- Initial values: $`b_0 = 0`$, $`b_1 = 0`$
- Learning rate: $`\alpha = 0.1`$
- Epochs: 1000
- The error term here is $`(\hat{y}_i - y_i)`$, predicted minus actual, the opposite convention from linear regression. There is no factor of 2 in these gradients, unlike the linear regression case, because cross-entropy has no squared term. The 2 in linear regression came from differentiating $`(y_i - \hat{y}_i)^2`$.

---

## Part 3: Logistic Regression in Matrix Form

The model and loss are the same as Part 2. The only change is notation: the two parameters are stacked into one vector, and all $n$ data points are handled at once with a matrix. This gives the same gradients as Part 2, but as a single matrix expression, which is the form needed for the neural network in v0.5, where there are far too many weights to write a separate formula for each.

### Setup

Stack the parameters into a vector, and build a design matrix $X$ with a column of ones followed by a column of the $x$ values:

```math
\vec{w} = \begin{pmatrix} b_0 \\ b_1 \end{pmatrix}, \qquad X = \begin{pmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \\ 1 & x_n \end{pmatrix}
```

$X$ is $`n \times 2`$ and $`\vec{w}`$ is $`2 \times 1`$. Each row of $X$ is one data point.

### Checking $`X\vec{w}`$ with a small example

Take $n = 3$ with $x = 2, 5, 7$:

```math
X\vec{w} = \begin{pmatrix} 1 & 2 \\ 1 & 5 \\ 1 & 7 \end{pmatrix} \begin{pmatrix} b_0 \\ b_1 \end{pmatrix} = \begin{pmatrix} b_0 + 2b_1 \\ b_0 + 5b_1 \\ b_0 + 7b_1 \end{pmatrix}
```

Each entry is $`b_0 + b_1 x_i`$, which is $`z_i`$ from Part 2. The column of ones is what makes $`b_0`$ appear in every row on its own. So in general:

$$\vec{z} = X\vec{w}, \qquad \vec{\hat{y}} = \sigma(X\vec{w})$$

where $`\sigma`$ is applied to each entry separately.

### Index form

Row $i$ of $X$ times $`\vec{w}`$ gives $`z_i`$. Written as a sum, with $`w_0 = b_0`$ and $`w_1 = b_1`$:

$$z_i = \sum_{j=0}^{1} X_{ij}  w_j = X_{i0}  w_0 + X_{i1}  w_1 = (1)(b_0) + (x_i)(b_1) = b_0 + b_1 x_i$$

### Deriving $`\frac{\partial z_i}{\partial w_j}`$

Only one term in the sum contains $`w_j`$, and its coefficient is $`X_{ij}`$:

$$\frac{\partial z_i}{\partial w_j} = X_{ij}$$

So $`\frac{\partial z_i}{\partial w_0} = 1`$ and $`\frac{\partial z_i}{\partial w_1} = x_i`$, matching Part 2.

### Combining the Chain Rule

From Part 2, $`\frac{\partial J}{\partial z_i} = \frac{1}{n}(\hat{y}_i - y_i)`$. Every $`z_i`$ depends on $`w_j`$, so sum over $i$:

$$\frac{\partial J}{\partial w_j} = \sum_{i=1}^{n} \frac{\partial J}{\partial z_i} \frac{\partial z_i}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n} X_{ij} (\hat{y}_i - y_i)$$

**Check against Part 2.** Setting $j = 0$ (where $`X_{i0} = 1`$) gives $`\frac{1}{n}\sum_{i}(\hat{y}_i - y_i)`$, and setting $j = 1$ (where $`X_{i1} = x_i`$) gives $`\frac{1}{n}\sum_{i} x_i(\hat{y}_i - y_i)`$. These are exactly the Part 2 gradients for $`b_0`$ and $`b_1`$.

### Finding the Matrix Form

A matrix-vector product sums over the **second** index of the matrix:

$$(A\vec{v})_j = \sum_{i} A_{ji}  v_i$$

In the gradient above, the sum is over $i$, which is the **first** index of $`X_{ij}`$. The transpose swaps the indices, $`(X^\top)_{ji} = X_{ij}`$, so:

$$\frac{\partial J}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n} (X^\top)_{ji} (\hat{y}_i - y_i) = \frac{1}{n}\left(X^\top(\vec{\hat{y}} - \vec{y})\right)_j$$

This holds for every $j$, so stacking the entries gives the full gradient:

$$\frac{\partial J}{\partial \vec{w}} = \frac{1}{n}X^\top(\vec{\hat{y}} - \vec{y})$$

**General rule:** when a gradient sums over the first index of a matrix, the matrix form uses its transpose. The same step gives the weight gradients in the neural network.

### Shape Check

$$\underbrace{X^\top}_{2 \times n} \underbrace{(\vec{\hat{y}} - \vec{y})}_{n \times 1} = \underbrace{\frac{\partial J}{\partial \vec{w}}}_{2 \times 1}$$

The gradient has the same shape as $`\vec{w}`$, as it must for the update below to make sense.

### Gradient Descent Update Rule

Both parameters update in one step:

$$\vec{w} \leftarrow \vec{w} - \alpha \frac{1}{n}X^\top(\vec{\hat{y}} - \vec{y})$$

### Implementation Notes

- Initial values: $`\vec{w} = \vec{0}`$
- Learning rate: $`\alpha = 0.1`$
- Epochs: 1000
- Same settings as Part 2, so the learned $`b_0`$ and $`b_1`$ should match Part 2 exactly. Any difference means a mistake in the matrix version.

---

## Part 4: Neural Network with One Hidden Layer

Logistic regression can only draw a straight decision boundary. A neural network adds a hidden layer in front of it: the hidden layer turns the inputs into new features, and the output layer is logistic regression on those features. This part derives every gradient the network needs, using the same method as Part 3: differentiate one entry, then spot the matrix product.

### Setup and Shapes

$n$ data points, each with 2 inputs, and $h$ hidden units.

| Symbol | What it is | Shape |
|---|---|---|
| $X$ | Inputs, one row per data point | $`n \times 2`$ |
| $`W_1`$ | Hidden layer weights, column $k$ belongs to hidden unit $k$ | $`2 \times h`$ |
| $`\vec{b}_1`$ | Hidden layer biases, one per hidden unit | $`1 \times h`$ |
| $`Z_1`$ | Hidden layer linear step | $`n \times h`$ |
| $`A_1`$ | Hidden layer output | $`n \times h`$ |
| $`\vec{w}_2`$ | Output weights, one per hidden unit | $`h \times 1`$ |
| $`b_2`$ | Output bias | scalar |
| $`\vec{z}_2`$ | Output linear step | $`n \times 1`$ |
| $`\vec{\hat{y}}`$ | Predicted probabilities | $`n \times 1`$ |

Indices used throughout: $i$ runs over data points ($`1, \dots, n`$), $j$ over inputs ($`1, 2`$), and $k$ over hidden units ($`1, \dots, h`$).

### Forward Pass

In matrix form:

```math
Z_1 = XW_1 + \vec{b}_1, \qquad A_1 = \tanh(Z_1), \qquad \vec{z}_2 = A_1 \vec{w}_2 + b_2, \qquad \vec{\hat{y}} = \sigma(\vec{z}_2)
```

The bias $`\vec{b}_1`$ is added to every row (NumPy broadcasting), and $`\tanh`$ and $`\sigma`$ are applied to each entry separately.

In index form, which is what the derivation works with:

$$(Z_1)_{ik} = \sum_{j} X_{ij} (W_1)_{jk} + (b_1)_k$$

$$(A_1)_{ik} = \tanh\left((Z_1)_{ik}\right)$$

$$(z_2)_i = \sum_{k} (A_1)_{ik} (w_2)_k + b_2$$

$$\hat{y}_i = \sigma\left((z_2)_i\right)$$

Each hidden unit $k$ does what the Part 2 model did: a weighted sum of the inputs plus a bias. The output layer is exactly Part 2's logistic regression, with $`A_1`$ in place of $X$.

The loss is the same cross-entropy as Part 2:

$$J = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

### Why the Hidden Layer Needs a Non-Linear Activation

Without $`\tanh`$, the network would be $`\vec{z}_2 = (XW_1)\vec{w}_2 = X(W_1\vec{w}_2)`$, which is a single linear model with weight vector $`W_1\vec{w}_2`$. Stacking linear layers adds nothing. The non-linear step is what lets the network combine several straight boundaries into a curved one.

### The Tanh Derivative

Write $`\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}`$. By the quotient rule, using $`\frac{d}{dz}(e^{z} - e^{-z}) = e^{z} + e^{-z}`$ and $`\frac{d}{dz}(e^{z} + e^{-z}) = e^{z} - e^{-z}`$:

$$\frac{d}{dz}\tanh(z) = \frac{(e^{z} + e^{-z})^2 - (e^{z} - e^{-z})^2}{(e^{z} + e^{-z})^2} = 1 - \tanh^2(z)$$

So, as with the sigmoid, the derivative can be written using the function's own output:

$$\frac{\partial (A_1)_{ik}}{\partial (Z_1)_{ik}} = 1 - (A_1)_{ik}^2$$

### Step 1: Gradient at the Output

From Part 2, the sigmoid and cross-entropy combine to give:

$$\frac{\partial J}{\partial (z_2)_i} = \frac{1}{n}(\hat{y}_i - y_i)$$

Call this vector $`\vec{\delta}_2 = \frac{\partial J}{\partial \vec{z}_2} = \frac{1}{n}(\vec{\hat{y}} - \vec{y})`$, shape $`n \times 1`$. Every other gradient is built from it.

### Step 2: Output Weights and Bias

From the index form, $`\frac{\partial (z_2)_i}{\partial (w_2)_k} = (A_1)_{ik}`$. The weight $`(w_2)_k`$ appears in every $`(z_2)_i`$, so sum over $i$:

$$\frac{\partial J}{\partial (w_2)_k} = \sum_{i=1}^{n} (\delta_2)_i (A_1)_{ik} = \sum_{i=1}^{n} (A_1^\top)_{ki} (\delta_2)_i$$

The sum is over the first index of $`A_1`$, so it becomes a transpose, exactly as in Part 3:

$$\frac{\partial J}{\partial \vec{w}_2} = A_1^\top \vec{\delta}_2$$

Shape check: $`(h \times n)(n \times 1) = h \times 1`$, the same as $`\vec{w}_2`$.

For the bias, $`\frac{\partial (z_2)_i}{\partial b_2} = 1`$, so:

$$\frac{\partial J}{\partial b_2} = \sum_{i=1}^{n} (\delta_2)_i$$

### Step 3: Passing the Error Back to the Hidden Layer

This step is new. From the index form, $`(A_1)_{ik}`$ appears in $`(z_2)_i`$ with coefficient $`(w_2)_k`$, so $`\frac{\partial (z_2)_i}{\partial (A_1)_{ik}} = (w_2)_k`$.

Unlike Step 2, there is no sum over data points here. $`(A_1)_{ik}`$ is hidden unit $k$'s output for data point $i$, and it only affects that same point's output $`(z_2)_i`$. So:

$$\frac{\partial J}{\partial (A_1)_{ik}} = (\delta_2)_i (w_2)_k$$

Every combination of a data point $i$ and a hidden unit $k$ gets the product of the output error at that point and the weight that unit feeds into the output. In matrix form this is an outer product:

$$\frac{\partial J}{\partial A_1} = \vec{\delta}_2 \vec{w}_2^\top$$

Shape check: $`(n \times 1)(1 \times h) = n \times h`$, the same as $`A_1`$.

The meaning: each hidden unit is blamed for the output error in proportion to how strongly it feeds into the output.

### Step 4: Through the Tanh

Each $`(A_1)_{ik}`$ depends only on its own $`(Z_1)_{ik}`$, so the chain rule has a single term:

$$\frac{\partial J}{\partial (Z_1)_{ik}} = \frac{\partial J}{\partial (A_1)_{ik}} \left(1 - (A_1)_{ik}^2\right)$$

This is entry-by-entry multiplication, written $`\odot`$. Call the result $`\Delta_1`$:

$$\Delta_1 = \frac{\partial J}{\partial Z_1} = \frac{\partial J}{\partial A_1} \odot (1 - A_1 \odot A_1)$$

Shape: $`n \times h`$. If a hidden unit's output is close to $`\pm 1`$, then $`1 - (A_1)_{ik}^2 \approx 0`$ and almost no gradient passes through. This is called saturation.

### Step 5: Hidden Weights and Biases

From the index form, $`(W_1)_{jk}`$ appears in $`(Z_1)_{ik}`$ with coefficient $`X_{ij}`$, and in no other column of $`Z_1`$. It appears for every data point $i$, so sum over $i$:

$$\frac{\partial J}{\partial (W_1)_{jk}} = \sum_{i=1}^{n} X_{ij} (\Delta_1)_{ik} = \sum_{i=1}^{n} (X^\top)_{ji} (\Delta_1)_{ik}$$

Again the sum is over the first index of $X$, so:

$$\frac{\partial J}{\partial W_1} = X^\top \Delta_1$$

Shape check: $`(2 \times n)(n \times h) = 2 \times h`$, the same as $`W_1`$.

For the biases, $`(b_1)_k`$ appears in $`(Z_1)_{ik}`$ with coefficient 1 for every $i$, so each bias gradient is a column sum:

$$\frac{\partial J}{\partial (b_1)_k} = \sum_{i=1}^{n} (\Delta_1)_{ik}$$

### Summary of the Backward Pass

| Step | Gradient | Shape |
|---|---|---|
| Output | $`\vec{\delta}_2 = \frac{1}{n}(\vec{\hat{y}} - \vec{y})`$ | $`n \times 1`$ |
| Output weights | $`\frac{\partial J}{\partial \vec{w}_2} = A_1^\top \vec{\delta}_2`$ | $`h \times 1`$ |
| Output bias | $`\frac{\partial J}{\partial b_2} = \sum_i (\delta_2)_i`$ | scalar |
| Back to hidden | $`\frac{\partial J}{\partial A_1} = \vec{\delta}_2 \vec{w}_2^\top`$ | $`n \times h`$ |
| Through tanh | $`\Delta_1 = \frac{\partial J}{\partial A_1} \odot (1 - A_1 \odot A_1)`$ | $`n \times h`$ |
| Hidden weights | $`\frac{\partial J}{\partial W_1} = X^\top \Delta_1`$ | $`2 \times h`$ |
| Hidden biases | $`\frac{\partial J}{\partial (b_1)_k} = \sum_i (\Delta_1)_{ik}`$ | $`1 \times h`$ |

Every line comes from one of two rules:

- **Linear step** $`Z = XW + \vec{b}`$ with incoming gradient $`G = \frac{\partial J}{\partial Z}`$: then $`\frac{\partial J}{\partial W} = X^\top G`$, $`\frac{\partial J}{\partial X} = G W^\top`$, and $`\frac{\partial J}{\partial \vec{b}}`$ is the column sums of $G$.
- **Entry-by-entry activation** $`A = g(Z)`$: then $`\frac{\partial J}{\partial Z} = \frac{\partial J}{\partial A} \odot g'(Z)`$.

Backpropagation is these two rules applied from the output back to the input, with each layer reusing the gradient from the layer above.

### Gradient Descent Update Rule

Every parameter updates the same way as before:

$$W_1 \leftarrow W_1 - \alpha \frac{\partial J}{\partial W_1}, \qquad \vec{b}_1 \leftarrow \vec{b}_1 - \alpha \frac{\partial J}{\partial \vec{b}_1}$$

$$\vec{w}_2 \leftarrow \vec{w}_2 - \alpha \frac{\partial J}{\partial \vec{w}_2}, \qquad b_2 \leftarrow b_2 - \alpha \frac{\partial J}{\partial b_2}$$

### Why the Weights Can't Start at Zero

In Parts 1 to 3 the parameters started at zero. Here that fails completely.

If $`W_1 = 0`$, $`\vec{b}_1 = \vec{0}`$ and $`\vec{w}_2 = \vec{0}`$, then $`Z_1 = 0`$, so $`A_1 = \tanh(0) = 0`$. Then:

- $`\frac{\partial J}{\partial \vec{w}_2} = A_1^\top \vec{\delta}_2 = \vec{0}`$, so $`\vec{w}_2`$ never moves.
- $`\frac{\partial J}{\partial A_1} = \vec{\delta}_2 \vec{w}_2^\top = 0`$, so $`\Delta_1 = 0`$ and $`W_1`$ never moves.

Only $`b_2`$ learns, so the network can only predict the same probability for every point.

A milder version of the same problem happens with any start where every hidden unit is identical: equal columns of $`W_1`$, equal entries of $`\vec{b}_1`$ and of $`\vec{w}_2`$. Then every column of $`A_1`$ is the same, every column of $`\frac{\partial J}{\partial A_1}`$ is the same, and so every column of $`W_1`$ gets the same update. The hidden units stay identical forever, and $h$ hidden units behave like one. This is called the symmetry problem.

The fix is to start the weights at small random values, so each hidden unit starts different. A standard choice for tanh is Xavier initialisation, drawing each entry of $`W_1`$ from a normal distribution with variance $`2 / (n_{\text{in}} + n_{\text{out}})`$, where $`n_{\text{in}} = 2`$ and $`n_{\text{out}} = h`$ are the numbers of inputs and outputs of the layer. This keeps $`Z_1`$ at a sensible size, so the tanh units start away from saturation.

### Why the Inputs Should Be Standardised

Two reasons, one carried over from v0 and one new:

1. **Conditioning.** The scikit-learn verification of v0 showed that with uncentred inputs ($x$ between 0 and 10), the loss surface is a long, narrow valley, and gradient descent needed around 50,000 epochs for logistic regression to converge. The same problem affects the hidden layer here, through $`X^\top \Delta_1`$.
2. **Saturation.** Large inputs make $`(Z_1)_{ik}`$ large, which pushes $`(A_1)_{ik}`$ towards $`\pm 1`$, which makes $`1 - (A_1)_{ik}^2 \approx 0`$ in Step 4. The gradient then barely reaches $`W_1`$, and the hidden layer learns very slowly.

Standardising each input column fixes both:

$$x' = \frac{x - \text{mean}(x)}{\text{std}(x)}$$

so every input has mean 0 and standard deviation 1.

### Implementation Notes

Each line of the backward pass maps to one line of NumPy:

| Gradient | NumPy |
|---|---|
| $`\vec{\delta}_2`$ | `dz2 = (y_pred - y) / n` |
| $`\frac{\partial J}{\partial \vec{w}_2}`$ | `dw2 = A1.T @ dz2` |
| $`\frac{\partial J}{\partial b_2}`$ | `db2 = np.sum(dz2)` |
| $`\frac{\partial J}{\partial A_1}`$ | `dA1 = np.outer(dz2, w2)` |
| $`\Delta_1`$ | `dZ1 = dA1 * (1 - A1**2)` |
| $`\frac{\partial J}{\partial W_1}`$ | `dW1 = X.T @ dZ1` |
| $`\frac{\partial J}{\partial \vec{b}_1}`$ | `db1 = np.sum(dZ1, axis = 0)` |

- `*` in NumPy is entry-by-entry multiplication ($`\odot`$), and `@` is matrix multiplication. Mixing them up is the most likely bug.
- Before training, check every gradient against a finite-difference estimate, $`\frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}`$. A decreasing loss is not enough to show the gradients are right.

