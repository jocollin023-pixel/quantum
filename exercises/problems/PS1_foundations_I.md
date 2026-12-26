# Problem Set 1: Foundations I (QM-01 to QM-03)

**Due:** end of week 2 · **Weight:** 1/6 of the problem-set grade · Units: $\hbar=m=1$ (and $\omega=1$ for the oscillator).

Submit one notebook that runs from a fresh kernel. For every numerical answer, give the evidence that it is converged.

---

### Problem 1: Predicting the finite-difference error (QM-01), 25 points

The infinite square well on $[0,L]$, $L=1$, is discretized with $N$ interior points ($h=L/(N+1)$) and the three-point Laplacian.

(a) Show that the discrete eigenvectors $\psi_j=\sin(k_nx_j)$, $k_n=n\pi/L$, are *exact*, with eigenvalues
$E_n^{(N)}=\frac{2}{h^2}\sin^2\frac{k_nh}{2}$.
(b) Expand to show $\frac{E_n^{(N)}-E_n}{E_n}=-\frac{(k_nh)^2}{12}+O(h^4)$.
(c) Using (b), predict the smallest $N$ for which the relative error of $E_{10}$ is below $10^{-4}$. Verify numerically with `eigh_tridiagonal`, testing both your $N$ and $N-1$.

### Problem 2: Bound states of the finite well (QM-02), 25 points

$V(x)=-V_0$ for $|x|<a$, zero otherwise, with $V_0=10$ and $a=1$.

(a) Derive the even and odd quantization conditions in terms of $z=ka$ and $z_0=a\sqrt{2V_0}$, and show that the number of bound states is $\lceil 2z_0/\pi\rceil$.
(b) Solve them with `brentq` to 10 significant digits.
(c) Solve the problem with finite differences on $[-12,12]$. Explain why the grid must contain the points $x=\pm a$, and which value of $V$ should be used there. Show second-order convergence.

### Problem 3: Ladder operators and truncation (QM-03), 25 points

(a) Show that $\langle n|x^4|n\rangle=\frac34(2n^2+2n+1)$.
(b) Build $X$ in a basis truncated at $n_\text{max}=20$, and compute $X^4$ by matrix multiplication. For which $n$ does $\mathrm{diag}(X^4)$ agree with (a), and why does it fail for the others?
(c) How must the truncation be chosen if you want $x^4$ correct on states $n<n_\text{max}$?

### Problem 4: Numerov shooting (QM-02/QM-03), 25 points

(a) Derive the Numerov recursion for $\psi''=-g(x)\psi$, $g=2(E-V)$, and its local error $O(h^6)$.
(b) Find the ground-state energy of the harmonic oscillator by integrating from $x=-8$ to $x=0$ and imposing $\psi'(0)=0$.
(c) Measure the order of convergence of $E_0$ for $N=100,200,400,800$ steps. Explain why it is 4, not 6.
