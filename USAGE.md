## Usage

### `rtresgev` — Riemannian Trust-Region eigensolver

```matlab
D        = rtresgev(A)          % 6 smallest eigenvalues of A
[V,D]    = rtresgev(A)          % eigenvectors V and eigenvalues D
[V,D,OPS] = rtresgev(A)        % also returns performance info

rtresgev(A,B)                   % generalized problem: A*V == B*V*D
rtresgev(A,[],...)              % standard problem A*V == V*D
rtresgev(A,K)                   % K smallest eigenvalues
rtresgev(A,B,K)
rtresgev(A,K,OPTS)              % with options struct
rtresgev(A,B,K,OPTS)

% Function handle interface (for large/implicit operators):
rtresgev(AFUN,N,K,OPTS)
rtresgev(AFUN,N,BFUN,K,OPTS)
```

`B` must be Hermitian positive definite and the same size as `A`. Its positive definiteness is assumed and not tested. When `A` and `B` are specified as function handles, they are called as `y = feval(AFUN, x)`.

### `irtresgev` — Implicit Riemannian Trust-Region eigensolver

Same calling conventions as `rtresgev`:

```matlab
D         = irtresgev(A)
[V,D]     = irtresgev(A)
[V,D,OPS] = irtresgev(A)
irtresgev(A,B,K,OPTS)
irtresgev(AFUN,N,BFUN,K,OPTS)
```

### Example

```matlab
A = delsq(numgrid('C',15));
B = speye(15);
[V,D] = rtresgev(A,B,5);
```

## Options (`OPTS` struct)

Both solvers accept an options struct with the following fields. Defaults are shown in `{braces}`.

| Field | Default | Description |
|-------|---------|-------------|
| `verbosity` | `{1}` | Verbose printing: `0` silent, `1` normal, `2` verbose |
| `x0` | `{random}` | Initial iterate (n-by-p matrix) |
| `tol` | `{1e-6}` | Outer convergence tolerance |
| `outerstop` | `{'resrel'}` | Outer convergence criterion: `'gradabs'`, `'gradrel'`, or `'resrel'` |
| `p` | `{k}` | Block size; must satisfy `k <= p <= n` |
| `maxouter` | `{100}` | Maximum outer iterations |
| `minouter` | `{0}` | Minimum outer iterations (default `2` when `randomize=1`) |
| `maxinner` | `{dim(T_xM)}` | Maximum inner iterations; default is tangent space dimension `n*p-(p²+p)/2` |
| `innerstop` | `{3}` | Bitmask for inner stopping: bit 1 = max iterations, bit 2 = RTR gradient-based, bit 4 = outer criterion satisfied |
| `kappa` | `{0.1}` | Inner convergence parameter (linear reduction); must satisfy `0 < kappa <= 1` |
| `theta` | `{1.0}` | Inner convergence parameter (superlinear rate); seeks order `theta+1` convergence; must satisfy `0 <= theta <= 2` |
| `rho_prime` | `{0.1}` (RTR) / `{0.5}` (IRTR) | Acceptance ratio parameter |
| `Delta_bar` | `{inf}` | Maximum trust-region size (RTR only) |
| `Delta0` | `{p*sqrt(3)}` | Initial trust-region size; must satisfy `0 <= Delta0 <= Delta_bar` (RTR only) |
| `Prec` | `{[]}` | Preconditioner function handle; called as `Peta = feval(Prec,X,BX,eta)` |
| `useSA` | `{false}` | Enable 2-D subspace acceleration (early iterations only) |
| `randomize` | `{0}` | Randomize initial model minimization solution; incompatible with preconditioning |
| `fout` | `{1}` | File identifier for output (stdout=1, stderr=2, or `fopen` handle) |
| `debug` | `{0}` | Enable debugging checks and output |
| `paramtest` | `{0}` | If `1`, test parameters, set defaults, and return them without running the algorithm |
| `Vtest` | `{[]}` | Reference subspace for convergence tracking; canonical sines stored in `OPS.sines` |
| `Ltest` | `{[]}` | Reference eigenvalues for error tracking; errors stored in `OPS.verrors` |

Any unrecognized fields in `OPTS` are passed through to the output `OPS` struct. For example:

```matlab
opts.desc = 'my favorite test';
[V,L,O] = rtresgev(A,B,k,opts);
O.desc   % returns 'my favorite test'
```

To inspect all parameter defaults without running the solver:

```matlab
defaultopts = rtresgev(A,B,k,struct('paramtest',1));
```

## Files

| File | Description |
|------|-------------|
| `rtresgev.m` | RTR eigensolver |
| `irtresgev.m` | IRTR eigensolver |
| `applyAtA.m` | Applies A'*A given a rectangular matrix A |
| `applyMat.m` | Wraps a matrix application in a function handle |
| `precDLP.m` | Example DLP preconditioner wrapper |