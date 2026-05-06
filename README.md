# MA402 Final Project: PETSc KSP Solver 2D Five-Point Stencil

## The Problem

This project translates the PETSc C tutorial `src/ksp/ksp/tutorials/ex2.c` into Python using `petsc4py`. The tutorial builds and solves a linear system $Ax = b$ where $A$ is the 2D five-point finite-difference Laplacian on an $m \times n$ grid.

For each grid point $(i, j)$, the stencil gives one equation:

$$4u_{i,j} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1} = b_{i,j}$$

The right-hand side is set from the exact solution $u = \mathbf{1}$ (all ones), so $b = A \cdot \mathbf{1}$. The solver finds $x$ such that $Ax = b$, and the error $\|x - u\|_2$ confirms it worked. The system is solved with PETSc's KSP framework.

## AI Translation Experience

**Reference C tutorial:** [`src/ksp/ksp/tutorials/ex2.c`](https://gitlab.com/petsc/petsc/-/blob/main/src/ksp/ksp/tutorials/ex2.c)

ChatGPT was used to translate `ex2.c` into a `petsc4py` Python script. The overall structure came through correctly. The stencil loop, matrix assembly, KSP setup, and error calculation were all right.

Five bugs needed to be fixed before the script would run:

|   | What the AI generated | What it should be | Why |
|---|---|---|---|
| 1 | `PETSc.Sys.Initialize(sys.argv)` | `petsc4py.init(sys.argv)` before importing PETSc | This function does not exist; petsc4py has its own init |
| 2 | `A.setSizes([PETSc.DECIDE, PETSc.DECIDE], [m*n, m*n])` | `A.setSizes((m*n, m*n))` | petsc4py takes a single tuple, not two separate lists |
| 3 | `A.setValues(Ii, cols, vals)` | `A.setValues([Ii], cols, vals)` | The row argument must be a list, not a bare integer |
| 4 | `u.setSizes(PETSc.DECIDE, m*n)` | `u.setSizes(m*n)` | petsc4py takes a single size argument |
| 5 | `PETSc.Sys.Finalize()` | *(removed)* | petsc4py finalizes automatically; this function does not exist |

All five bugs were cases where the AI used C PETSc syntax that does not exist in the Python bindings. After fixing them, the script ran correctly.

## Documented Functions

Three poorly-documented petsc4py functions used in the solver were traced from Python through the Cython wrapper to the underlying C function and documented.

| File | Function | C counterpart | Original docstring |
|---|---|---|---|
| `docs/ksp_get_iteration_number.md` | `KSP.getIterationNumber` | `KSPGetIterationNumber` in `iterativ.c` | `"Use its property."` |
| `docs/mat_get_ownership_range.md` | `Mat.getOwnershipRange` | `MatGetOwnershipRange` in `matrix.c` | 7-line stub with no parameter explanation |
| `docs/mat_set_option.md` | `Mat.setOption` | `MatSetOption` in `matrix.c` | `"Set option."` |
