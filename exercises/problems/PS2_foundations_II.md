# Problem Set 2: Foundations II (QM-04 to QM-08)

**Due:** end of week 4 · Units: $\hbar=m=\omega=1$.

---

### Problem 1: Perturbation series of the quartic oscillator (QM-04), 25 points

$H=\frac{p^2}{2}+\frac{x^2}{2}+\lambda x^4$.

(a) Using $\langle n|x^4|n\rangle$ (PS1) and $\langle m|x^4|0\rangle$, derive $E_0=\frac12+\frac34\lambda-\frac{21}8\lambda^2+O(\lambda^3)$.
(b) Diagonalize $H$ in a truncated oscillator basis for $\lambda=10^{-3}\dots8\times10^{-3}$. Extract the second-order coefficient by fitting $(E_0-\frac12-\frac34\lambda)/\lambda^2$ against $\lambda$. Check your result against (a), and estimate the third-order coefficient.
(c) Why does a least-squares fit work better here than reading off the smallest $\lambda$?

### Problem 2: Tunnelling splitting of a double well (QM-05), 25 points

$V(x)=(x^2-a^2)^2$.

(a) Show that the instanton action between the minima is $S_0=\int_{-a}^a\sqrt{2V}\,dx=\frac{4\sqrt2}3a^3$.
(b) Compute the splitting $\Delta=E_1-E_0$ with finite differences for $a=1.2,1.4,\dots,2.0$.
(c) Semiclassics predicts $\Delta\propto\sqrt{S_0}\,e^{-S_0}$ for large $S_0$. Test this with the local slopes of $\ln\Delta$ and of $\ln(\Delta/\sqrt{S_0})$ against $S_0$.

### Problem 3: Quantum bouncing ball (QM-07), 20 points

$V(x)=x$ for $x>0$, with an infinite wall at $x=0$.

(a) Show that $E_n=-a_n/2^{1/3}$, where $a_n$ are the zeros of $\mathrm{Ai}$.
(b) Verify the first five levels with finite differences, and show second-order convergence.

### Problem 4: Nearly-free electrons (QM-08), 30 points

$V(x)=2V_1\cos(2\pi x)$ (lattice constant 1).

(a) Using degenerate perturbation theory between $|k\rangle$ and $|k-2\pi\rangle$ at $k=\pi$, show that the first gap is $2|V_1|+O(V_1^2)$.
(b) Compute the gap in a plane-wave basis for $V_1=0.5,0.1,0.02$, and show that the deviation from $2|V_1|$ is of relative order $V_1^2$.
(c) For which $V_1$ does the nearly-free picture fail by more than 1 %?
