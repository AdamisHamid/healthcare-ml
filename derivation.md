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
