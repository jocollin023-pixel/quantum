# Problem Set 5: Approximation Methods and Scattering (AP-01 to AP-03, SC-01 to SC-03)

**Due:** end of week 12 · Units: $\hbar=m=1$ (atomic units for hydrogen).

---

### Problem 1: A Gaussian trial function for hydrogen (AP-01), 20 points

(a) For $\phi=e^{-\alpha r^2}$, show that $E(\alpha)=\frac32\alpha-2\sqrt{2\alpha/\pi}$, so that $\alpha^*=\frac8{9\pi}$ and $E^*=-\frac4{3\pi}=-0.4244$.
(b) Verify $E(\alpha^*)$ by numerical quadrature of $\langle T\rangle$ and $\langle V\rangle$, and by a bounded minimization.
(c) Why is the error (15 %) so large, although the variational principle guarantees an upper bound?

### Problem 2: WKB for $V=|x|$ (AP-03), 25 points

(a) Show that Bohr–Sommerfeld quantization with the Maslov index $\frac12$ gives $E_n=\big[\frac{3\pi(n+\frac12)}{4\sqrt2}\big]^{2/3}$.
(b) The exact levels are $-a'_k/2^{1/3}$ (even states) and $-a_k/2^{1/3}$ (odd states). Tabulate the relative error for $n=0\dots20$, and determine its power law in $n$.

### Problem 3: The cubic oscillator (AP-02), 20 points

$H=\frac{p^2}2+\frac{x^2}2+\lambda x^3$.

(a) Show that first-order PT vanishes and that $E_0^{(2)}=-\frac{11}8\lambda^2$.
(b) Confirm with a truncated-basis diagonalization for $\lambda=10^{-3},2\times10^{-3},4\times10^{-3}$. Strictly, the cubic potential has no bound states. Why does the diagonalization still give a sensible answer?

### Problem 4: Two zero-range limits (SC-01/SC-03), 35 points

(a) For $V=\alpha\,\delta(x)$, derive $T(E)=1/(1+\alpha^2/2E)$. Verify it as the limit of a rectangular barrier of height $\alpha/w$ and width $w\to0$. What is the order of convergence in $w$?
(b) For the attractive 3D square well ($V_0=1$, $a=1$), derive the scattering length $a_s=a\big(1-\frac{\tan Ka}{Ka}\big)$, $K=\sqrt{2V_0}$. Check it with $a_s=-\lim_{k\to0}\tan\delta_0/k$.
(c) Interpret the sign and magnitude of $a_s$. How close is this well to binding a state?
