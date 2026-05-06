# `Mat.getOwnershipRange`

## Problem Description

When running in parallel, PETSc splits a matrix across multiple processors.
Each processor gets a chunk of rows to work with. Before filling in the matrix,
each processor needs to know which rows are its responsibility.
`Mat.getOwnershipRange` gives the matrix range each MPI process is responsible for.
In the `ex2.c` translation, this is called before the assembly loop so each
processor only fills in its own rows.

---

## NumPy-Style Docstring

```python
def getOwnershipRange(self) -> tuple[int, int]:
    """Return the range of matrix rows owned by this MPI process.

    Each process can call this on its own (not collective).

    For matrices that own values by row. Does not apply to `MATELEMENTAL`
    or `MATSCALAPACK`, which partition matrices differently.

    Returns
    -------
    rstart : int
        The global index of the first local row.
    rend : int
        One more than the global index of the last local row.

        This process owns rows `rstart, rstart+1, ..., rend-1`.
        For example, if `rstart=4` and `rend=8`, this process owns
        rows 4, 5, 6, and 7.

    Notes
    -----
    On a single process, `rstart` is `0` and `rend` is the total
    number of rows.

    On multiple processes, the row split is determined by:

    - the local size passed to `Mat.setSizes()` or `Mat.createAIJ()`,
    - or, if `PETSC_DECIDE` was passed, by `PetscSplitOwnership` (which
      divides rows roughly evenly), or
    - by the `DM` if the matrix was made with `DM.createMatrix()`.

    For DMDA-created matrices, prefer `DMDA.getGhostCorners()` to get
    the local index ranges.

    See Also
    --------
    Mat.getOwnershipRanges, Mat.getOwnershipRangeColumn,
    Mat.getOwnershipRangesColumn, Mat.setSizes

    """
```

---

## The Cython Bridge

**petsc4py source** - [`src/binding/petsc4py/src/petsc4py/PETSc/Mat.pyx`](https://gitlab.com/petsc/petsc/-/blob/main/src/binding/petsc4py/src/petsc4py/PETSc/Mat.pyx):

```cython
def getOwnershipRange(self) -> tuple[int, int]:
    """Return the locally owned range of rows.

    Not collective.

    See Also
    --------
    getOwnershipRanges, getOwnershipRangeColumn, petsc.MatGetOwnershipRange

    """
    cdef PetscInt ival1 = 0, ival2 = 0
    CHKERR(MatGetOwnershipRange(self.mat, &ival1, &ival2))
    return (toInt(ival1), toInt(ival2))
```

**Return: tuple[ival1, ival2] -**
Two C integer variables are passed to the C function to be set. `toInt()` converts them
from a C integer to a Python `int`.

**Underlying C function**: `MatGetOwnershipRange`

---

## C Source (PETSc GitLab)

- **Header declaration**:
  [`include/petscmat.h`](https://gitlab.com/petsc/petsc/-/blob/main/include/petscmat.h)
  ```c
  PETSC_EXTERN PetscErrorCode MatGetOwnershipRange(Mat, PetscInt *, PetscInt *);
  ```
  The first `PetscInt *` gets `rstart`, the second gets `rend`. Both are Python `int`.

- **Implementation**:
  [`src/mat/interface/matrix.c`](https://gitlab.com/petsc/petsc/-/blob/main/src/mat/interface/matrix.c)
  (search for `MatGetOwnershipRange`)

---

## Minimal Working Example

```python
import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc

# Create an 8x8 sparse matrix
n = 8
A = PETSc.Mat().createAIJ([n, n], nnz=3)

# Ask PETSc which rows this process owns, then fill only those
rstart, rend = A.getOwnershipRange()
print(f"This process owns rows [{rstart}, {rend})")

# Fill the local rows with a tridiagonal pattern
for row in range(rstart, rend):
    A[row, row] = 2.0
    if row > 0:     A[row, row-1] = -1.0
    if row < n-1:   A[row, row+1] = -1.0

# Final assembly — flushes any cross-process inserts
A.assemblyBegin()
A.assemblyEnd()
```

**Expected output (single process):**
```
This process owns rows [0, 8)
```

On multiple MPI ranks, each process would print a different sub-range
covering the rows it owns.
