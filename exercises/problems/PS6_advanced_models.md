# Problem Set 6: Advanced Quantum Models (ADV-01 to ADV-06)

**Due:** end of week 14 · Hopping and exchange energies set to 1 unless stated.

---

### Problem 1: Weak-disorder localization length (ADV-01), 25 points

Anderson chain with on-site energies uniform in $[-W/2,W/2]$.

(a) Second-order perturbation theory (Thouless) gives the Lyapunov exponent $\gamma(E)=\frac{W^2}{96(1-E^2/4)}$ away from the band centre and band edges. Explain why $E=0$ is anomalous.
(b) Compute $\gamma(E=1)$ with the transfer-matrix recursion, vectorized over 1000 independent chains, for $W=0.5$ and $W=0.25$. Give statistical error bars. Start with chains of length 20 000; then think about the transient caused by the initial vector, and how long the chains and the discarded burn-in must be compared with $1/\gamma$.
(c) Does $\gamma/W^2$ agree with the prediction within errors? What is the size of the deviation, and how does it change with $W$?

### Problem 2: SSH edge-mode splitting (ADV-02), 25 points

Open SSH chain of $N_c$ cells with intra-cell hopping $v$ and inter-cell hopping $w$, $v<w$.

(a) Explain why the two edge modes hybridize, and argue that their splitting scales as $(v/w)^{N_c}$.
(b) Compute the lowest $|E|$ for $N_c=6\dots18$ and $v/w=0.5$ and $0.3$. Determine the prefactor $|E_\text{min}|/(v/w)^{N_c}$ and identify it in closed form.

### Problem 3: Chern numbers of the Qi–Wu–Zhang model (ADV-04), 20 points

$h(\mathbf k)=\sin k_x\,\sigma_x+\sin k_y\,\sigma_y+(u+\cos k_x+\cos k_y)\sigma_z$.

(a) Using the degree of the map $\mathbf k\mapsto\hat{\mathbf d}(\mathbf k)$, predict $C$ for $u=-3,-1,1,3$.
(b) Implement the Fukui–Hatsugai–Suzuki method on a $24\times24$ grid, and verify (a). Why is the result an exact integer for any grid that resolves the gap?

### Problem 4: The XX chain: ED vs free fermions (ADV-05/ADV-06), 30 points

$H=\sum_i(S^x_iS^x_{i+1}+S^y_iS^y_{i+1})$, periodic, even $N$, in the sector $S^z_\text{tot}=0$.

(a) Using Jordan–Wigner, show that $H=\frac12\sum_i(c_i^\dagger c_{i+1}+\text{h.c.})$ plus a boundary term. Show that the fermions are periodic when $N/2$ is odd and antiperiodic when $N/2$ is even.
(b) Compare ED (for $N=8\dots20$) with the free-fermion ground-state energy to machine precision.
(c) Show that $e_N=-\frac1\pi-\frac{\pi}{6N^2}+O(N^{-4})$, and identify the central charge and velocity.
