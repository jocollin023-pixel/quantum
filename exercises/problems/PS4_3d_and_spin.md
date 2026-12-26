# Problem Set 4: Three-Dimensional Problems and Spin (3D-01 to 3D-05, SP-01 to SP-03)

**Due:** end of week 9 · Atomic units ($\hbar=m_e=e=1$) for hydrogen; $\hbar=m=1$ otherwise.

---

### Problem 1: Degeneracies and Weyl's law in a cube (3D-01), 20 points

For a cube of side 1, $E=\frac{\pi^2}2(n_1^2+n_2^2+n_3^2)$.

(a) Find the degeneracies of $n_1^2+n_2^2+n_3^2=3,27,41,54$. Which degeneracies are "accidental" (not explained by permutations)?
(b) Count the states with $n_1^2+n_2^2+n_3^2\le R^2$ for $R=10,20,40$, and compare with the Weyl law including the surface term, $\mathcal N\approx\frac{\pi R^3}6-\frac{3\pi R^2}8$.

### Problem 2: Hydrogen on a radial grid (3D-03), 25 points

(a) Solve $-\frac12u''+\big[-\frac1r+\frac{l(l+1)}{2r^2}\big]u=Eu$ on a uniform grid ($R=80$, $N=6000$) for $l=0,1$. Verify $E_n=-1/2n^2$ and the $l$-degeneracy.
(b) Compute $\langle r\rangle$ for 1s and 2p, and compare with $\frac12[3n^2-l(l+1)]$.

### Problem 3: Stark effect (3D-04), 30 points

(a) Use SymPy to compute $\langle2s|z|2p_0\rangle$, and derive the linear Stark splitting of $n=2$.
(b) The static polarizability of 1s is $\alpha=\frac92$. Compute it numerically with the Dalgarno–Lewis method: solve $(H_{l=1}-E_{1s})f=r\,u_{1s}$ on the radial grid and use $\alpha=\frac23\langle ru_{1s}|f\rangle$. Show convergence in $N$ and $R$.
(c) Why is a direct sum over discrete $p$ states of the box a poor way to compute $\alpha$?

### Problem 4: Landé factors (3D-05/SP-02), 25 points

A $p$ electron with $H=\xi\,\mathbf L\cdot\mathbf S+B(L_z+2S_z)$, $\xi=1$.

(a) Derive $g_J=1+\frac{J(J+1)+S(S+1)-L(L+1)}{2J(J+1)}$ for $J=\frac32,\frac12$.
(b) Build $H$ from Kronecker products, take $B=10^{-4}$, and extract $g_J$ from the linear Zeeman shifts $g_Jm_JB$.
