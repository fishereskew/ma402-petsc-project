# `KSP.getIterationNumber`

## Problem Description

After calling `ksp.solve(b, x)`, knowing the number of iterations solver
took to find the answer can be valuable. `KSP.getIterationNumber` returns that count.

Fewer iterations means the solver converged faster. This is useful for comparing
different solver settings or checking that the solver is behaving as expected.

In the `ex2.c` translation, this is called right after the solve to print the
iteration count alongside the error norm.

---

## NumPy-Style Docstring

```python
def getIterationNumber(self) -> int:
    """Return the current iteration number.

    If called after `ksp.solve()` has finished, returns the total number
    of iterations the solver used. If called during a solve (for example,
    from a monitor callback) on the ith iteration, it returns i - 1.
    Each process can call this on its own (not collective).

    Returns
    -------
    its : int
        The number of iterations.

    Notes
    -----
    The count resets at the start of each `ksp.solve()` call. If you
    call `solve()` multiple times and want the total across all solves,
    use `ksp.getTotalIterations()` instead.

    See Also
    --------
    KSP.getTotalIterations, KSP.getResidualNorm, KSP.buildResidual

    """
```

---

## The Cython Bridge

**petsc4py source** - [`src/binding/petsc4py/src/petsc4py/PETSc/KSP.pyx`](https://gitlab.com/petsc/petsc/-/blob/main/src/binding/petsc4py/src/petsc4py/PETSc/KSP.pyx):

```cython
def getIterationNumber(self) -> int:
    """Use `its` property."""
    cdef PetscInt ival = 0
    CHKERR(KSPGetIterationNumber(self.ksp, &ival))
    return toInt(ival)
```
**Return: ival -**
The wrapper creates a C integer variable `ival`, passes it to the C function to
be set, then uses `toInt()` to convert it to a Python `int`.

**Underlying C function**: `KSPGetIterationNumber`

---

## C Source (PETSc GitLab)

- **Header declaration**:
  [`include/petscksp.h`](https://gitlab.com/petsc/petsc/-/blob/main/include/petscksp.h)
  ```c
  PETSC_EXTERN PetscErrorCode KSPGetIterationNumber(KSP, PetscInt *);
  ```
  `PetscInt` (C integer type) maps to Python `int`.

- **Implementation**:
  [`src/ksp/ksp/interface/iterativ.c`](https://gitlab.com/petsc/petsc/-/blob/main/src/ksp/ksp/interface/iterativ.c)
  (search for `KSPGetIterationNumber`)

---

## Minimal Working Example

```python
import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc

# Build a tridiagonal 1D Laplacian system
n = 50
A = PETSc.Mat().createAIJ([n, n], nnz=3)
for i in range(n):
    A[i, i] = 2.0
    if i > 0:     A[i, i-1] = -1.0
    if i < n-1:   A[i, i+1] = -1.0
A.assemblyBegin(); A.assemblyEnd()

# Right-hand side: all ones
x, b = A.createVecs()
b.set(1.0)

# Configure the KSP solver
ksp = PETSc.KSP().create()
ksp.setOperators(A)
ksp.getPC().setType(PETSc.PC.Type.NONE)  # disable preconditioning so GMRES does real iterations
ksp.setFromOptions()
ksp.solve(b, x)

# Retrieve and print the iteration count from the most recent solve
its = ksp.getIterationNumber()
print(f"Solved in {its} iterations")
```

**Expected output (default GMRES solver):**
```
Solved in 25 iterations
```
