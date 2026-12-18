# SSH Model: Topological Phase Classification with ML
 
Models the SSH chain's Bloch Hamiltonian and topological winding number, then trains a logistic regression classifier to predict the phase from (t1, t2) and tests how it behaves near the phase transition under added noise.
 
## Background
 
The Su–Schrieffer–Heeger (SSH) model is a simple one-dimensional quantum physics model. It describes electrons hopping along a chain with alternating bond strengths, and is commonly used to study basic topological phases and edge states in materials. There are two hopping parameters in the SSH model: `t1`, the hopping strength inside a unit cell, and `t2`, the hopping strength between adjacent unit cells. The SSH model has two phases: topological (`t2 > t1`) and trivial (`t1 > t2`).
 
The winding number, which checks whether the (d_x, d_y) curve winds around the origin, can be used to determine which phase the system is in. This (d_x, d_y) vector comes directly from writing the Bloch Hamiltonian as `H(k) = d_x(k)σ_x + d_y(k)σ_y`. A winding number of 1 predicts the existence of edge states at the boundaries of the chain, while a winding number of 0 does not. Because the winding number is always an integer, it can only change if the loop passes through the origin. Otherwise the loop can be stretched around continuously without ever crossing it, so W stays fixed.
 
When I tested this numerically at exactly `t1 = t2`, the code returned W = 0.5 instead of a clean integer. This makes sense, since the loop passes exactly through the origin at that point, where the angle of (d_x, d_y) is undefined.
 
## What's in this repo
 
- `band_structure.py`: builds the Bloch Hamiltonian H(k) and plots the energy bands for trivial vs topological parameter choices
- `winding_number.py`: computes the d(k) loop and the winding number numerically, confirming it matches theory
- `dataset.py`: generates 2000 random (t1, t2) pairs and labels each one with its winding number
- `LogisticRegression_model.py`: trains the classifier, reports test accuracy, and plots the decision boundary
- `disorder_robustness.py`: tests the trained classifier on noisy points placed on the phase boundary
- `figures/`: the plots shown below
 
## How to run
 
```
pip install -r requirements.txt
python band_structure.py
python winding_number.py
python LogisticRegression_model.py
python disorder_robustness.py
```
 
## Results
 
### Band structure and winding number
 
![Band structure](figures/ssh_band_structure.png)
 
Visually, the two band structures are nearly identical: same gap, same energy range. This shows that band structure alone can't tell you which phase you're in. That is exactly why the winding number is needed: it captures the topological difference that a band plot cannot.
 
![Winding loops](figures/winding_loops.png)
 
The two circles differ in whether they enclose the red dot (the origin). The trivial case's loop stays entirely to one side, while the topological case's loop wraps completely around it.
 
### Classifier
 
![Logistic regression](figures/LogisticRegression.png)
 
I trained a logistic regression classifier on 2000 labeled (t1, t2) samples, split 80/20 into training and test sets. I chose a simple model because there are only two phases and the boundary between them is a straight line, so a more complex model wasn't needed. On the 400 held-out test points the classifier reached an accuracy of 0.9875, meaning 395 were classified correctly.
 
The model never saw the Hamiltonian or the winding-number formula, only (t1, t2) values and their phase labels, yet it recovered the phase boundary: its learned boundary (the shaded regions) lies almost exactly on the true line `t1 = t2`. The errors occur only very close to that line. Because the learned boundary is very slightly off the true diagonal, points where t1 and t2 are nearly equal, such as t1 ≈ 1.202311, t2 ≈ 1.210850, can land on the wrong side of it.
 
This model was trained and tested only on clean data, which is why the next section tests it under disorder.
 
### Disorder robustness
 
To test whether the classifier still works near the phase transition, where the two phases are hardest to tell apart, I placed 300 points exactly on the boundary (`t1 = t2`). I then added random noise to t1 and t2 separately, with standard deviation σ from 0 to 0.3. The model was trained only on clean data, so it had never seen this noise. For each noisy point, I recomputed the true label with my `winding_number` function and compared it to the model's prediction.
 
![Disorder robustness](figures/Disorder_robustness.png)
 
Accuracy rises quickly and then levels off. At σ = 0.01 it is 0.863, at σ = 0.05 it is 0.967, and from σ = 0.1 to 0.3 it stays between 0.977 and 0.993. The classifier is not breaking down under disorder. It struggles only when points are almost exactly on the transition, and it recovers as soon as they move slightly away.
 
At σ = 0 accuracy is only 0.580, but this point does not measure the model's quality. With no noise, every point sits exactly on `t1 = t2`, where the winding number is exactly 0.5, and Python's `round()` turns 0.5 into 0 for all of them. The model's boundary is slightly off the diagonal, so it predicts a mix of 0 and 1, and the two disagree.
 
### Limitations
 
- This test applies noise to t1 and t2 as a whole, which is a simplified version of real disorder, where each bond in the chain varies independently.
- Large noise can push values outside the range 0 to 2 that the model was trained on.
- Because the noise is not seeded, the exact numbers change slightly between runs.
 
