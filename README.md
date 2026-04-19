# RTRESGEV

RTRESGEV contains implementations of **Riemannian Trust-Region methods for the computation of Extreme Generalized Symmetric Eigenvalues**. This software provides two separate eigenvalue solvers: one based on the Riemannian trust-region (RTR) method and the other based on the implicit Riemannian trust-region (IRTR) method. Both are block, preconditioned eigensolvers with provably robust global convergence properties and superlinear local convergence.

RTRESGEV currently provides implementations in MATLAB, with implementations of the IRTR solvers in [Trilinos](https://trilinos.github.io/)/[Anasazi](https://trilinos.github.io/anasazi.html) in the Trilinos 9 release (Oct 2008). These are specially tailored implementations of the RTR methods for this problem; for more general implementations applicable to a wider variety of Riemannian optimization problems, see the [GenRTR package](https://github.com/cgbaker/genrtr).

## Problem Description

The solvers implement the RTR and IRTR Riemannian optimization solvers applied to the problem of minimizing the generalized Rayleigh quotient over the Grassmann manifold. Given a matrix pencil **(A,B)**, where **A** is symmetric/Hermitian and **B** is symmetric/Hermitian positive definite, the solvers compute the leftmost (i.e., smallest algebraic) eigenvalues of **(A,B)**. To compute the rightmost eigenvalues, submit the pencil **(-A,B)**.

## Publications

RTR and IRTR solvers for general Riemannian optimization:

- [Trust-region methods on Riemannian manifolds](https://link.springer.com/article/10.1007/s10208-005-0179-9)
- [An implicit trust-region method on Riemannian manifolds](https://ieeexplore.ieee.org/document/8178998)

Eigenvalue-specific applications:

- [A truncated-CG style method for symmetric generalized eigenvalue problems](https://www.sciencedirect.com/science/article/pii/S0377042705006163)
- [An Implicit Riemannian Trust-Region Method for the Symmetric Generalized Eigenvalue Problem](https://link.springer.com/chapter/10.1007/11758501_32)
- [Adaptive model trust region methods for generalized eigenvalue problems](https://dl.acm.org/doi/10.1007/11428831_5)

## Authors

- [Chris Baker](https://cgbaker.net), NVIDIA
- [Pierre-Antoine Absil](https://sites.uclouvain.be/absil/), Université catholique de Louvain
- [Kyle Gallivan](http://www.math.fsu.edu/~gallivan/), Florida State University

## Funding

- National Science Foundation Award 032944: "Collaborative Research: Model Reduction of Dynamical Systems for Real Time Control"
- National Science Foundation Award 9912415: "Efficient Algorithms for Large Scale Dynamical Systems"

## Related Software

- [JD Gateway](https://hochsten.win.tue.nl/jd/overview.html)
- Andrew Knyazev's [preconditioned eigensolvers page](https://www.netlib.org/utk/people/JackDongarra/etemplates/node410.html)
- [GenRTR package](https://github.com/cgbaker/genrtr) — general Riemannian optimization
