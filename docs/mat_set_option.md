# `Mat.setOption`

## Problem Description

PETSc matrices have settings you can turn on or off to change how they behave.
`Mat.setOption` allows users to turn them on or off.
In the `ex2.c` translation, it is used to tell PETSc that the matrix is
symmetric (equal to its own transpose). This lets PETSc use faster solvers and
preconditioners that only work on symmetric matrices.

---

## NumPy-Style Docstring

```python
def setOption(self, option: Mat.Option, flag: bool) -> None:
    """Set a parameter option for a matrix.

    Logically collective for many options (such as `SPD`). Some options,
    like `MAT_ROW_ORIENTED`, are not collective. All processes that share
    the matrix must pass the same `flag` value, with the exceptions of
    `MAT_UNUSED_NONZERO_LOCATION_ERR` and `MAT_ROW_ORIENTED`.

    Parameters
    ----------
    option : Mat.Option
        Which setting to change. Common choices:

        | Python constant                           | What it does                                          |
        |-------------------------------------------|-------------------------------------------------------|
        | `Mat.Option.SYMMETRIC`                    | Matrix is symmetric in structure and value (A = Aᵀ)   |
        | `Mat.Option.SPD`                          | Matrix is symmetric positive definite                 |
        | `Mat.Option.HERMITIAN`                    | Transpose equals the complex conjugate                |
        | `Mat.Option.STRUCTURALLY_SYMMETRIC`       | Nonzero pattern is symmetric (values may not be)      |
        | `Mat.Option.IGNORE_ZERO_ENTRIES`          | Don't store values that are exactly 0.0 (`MATAIJ`, `MATIS` only) |
        | `Mat.Option.NEW_NONZERO_ALLOCATION_ERR`   | Raise an error on insertions outside the preallocated pattern (`MATAIJ`, `MATBAIJ` only) |
        | `Mat.Option.KEEP_NONZERO_PATTERN`         | After `Mat.zeroRows()`, keep the zeroed entries in the sparsity pattern (does not apply to `Mat.zeroRowsColumns()`) |
        | `Mat.Option.IGNORE_OFF_PROC_ENTRIES`      | Drop any entries destined for other processes         |

    flag : bool
        `True` to turn the option on, `False` to turn it off.

    Returns
    -------
    None

    Notes
    -----
    Setting `Mat.Option.SYMMETRIC` does not check whether the matrix is
    actually symmetric - it just records the claim. Solvers that depend
    on symmetry may give wrong answers if the flag is wrong.

    Some options apply only to specific matrix types and are ignored
    by others. A few options will raise an error if used with an
    unsupported type.

    Symmetry-related flags (`SYMMETRIC`, `HERMITIAN`, `SPD`) are reset
    to "unknown" by `Mat.assemblyEnd()` unless the corresponding
    `*_ETERNAL` option has been set. Set them after the final assembly,
    or set the eternal flag if the matrix is reassembled and the property
    is preserved.

    See Also
    --------
    MatOption, Mat, Mat.getOption

    """
```

---

## The Cython Bridge

**petsc4py source** - [`src/binding/petsc4py/src/petsc4py/PETSc/Mat.pyx`](https://gitlab.com/petsc/petsc/-/blob/main/src/binding/petsc4py/src/petsc4py/PETSc/Mat.pyx):

```cython
def setOption(self, option: Option, flag: bool) -> None:
    """Set option.

    Collective.

    See Also
    --------
    getOption, petsc.MatSetOption

    """
    CHKERR(MatSetOption(self.mat, option, flag))
```

**Input: option, bool -**
The option value and boolean flag are passed straight
through to the C function. The option value is an enum specifiying which
behavior flag to change (e.g., `SYMMETRIC`, `IGNORE_ZERO_ENTRIES`).
The flag value can be `true` or `false` to turn the option on or off.
Cython handles converting the Python `bool` to a C `PetscBool` automatically.

**Underlying C function**: `MatSetOption`

---

## C Source (PETSc GitLab)

- **Header declaration**:
  [`include/petscmat.h`](https://gitlab.com/petsc/petsc/-/blob/main/include/petscmat.h)
  ```c
  PETSC_EXTERN PetscErrorCode MatSetOption(Mat, MatOption, PetscBool);
  ```
  `MatOption` is a C enum that maps to `Mat.Option` in Python.
  `PetscBool` maps to Python `bool`.

- **Implementation**:
  [`src/mat/interface/matrix.c`](https://gitlab.com/petsc/petsc/-/blob/main/src/mat/interface/matrix.c)
  (search for `MatSetOption`)

---

## Minimal Working Example

```python
import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc

n = 10
A = PETSc.Mat().createAIJ([n, n], nnz=3)
for i in range(n):
    A[i, i] = 2.0
    if i > 0:     A[i, i-1] = -1.0
    if i < n-1:   A[i, i+1] = -1.0
A.assemblyBegin()
A.assemblyEnd()

# Tell PETSc the matrix is symmetric so it can use ICC
A.setOption(PETSc.Mat.Option.SYMMETRIC, True)

ksp = PETSc.KSP().create()
ksp.setOperators(A)
ksp.setType(PETSc.KSP.Type.CG)
ksp.getPC().setType(PETSc.PC.Type.ICC)  # only works with SYMMETRIC flag set
ksp.solve(*A.createVecs()[::-1])
print(f"Solved in {ksp.getIterationNumber()} iterations")
```
