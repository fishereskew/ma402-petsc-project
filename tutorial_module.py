#!/usr/bin/env python3
import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc

def solve(m=8, n=7):
    """Translate and solve the ex2.c linear system.

    Builds the 2D five-point stencil matrix on an m x n grid, sets the
    exact solution to all-ones, computes the right-hand side b = A*u,
    solves A*x = b with KSP, and returns the computed solution and error.

    Parameters
    ----------
    m : int
        Number of mesh points in the x-direction (default 8).
    n : int
        Number of mesh points in the y-direction (default 7).

    Returns
    -------
    x_array : numpy.ndarray, shape (m, n)
        Computed solution reshaped onto the 2D grid.
    norm : float
        2-norm of the error ||x - u||.
    its : int
        Number of KSP iterations taken.
    """
    import numpy as np

    # --- Create matrix A ---
    A = PETSc.Mat().create(comm=PETSc.COMM_WORLD)
    A.setSizes((m*n, m*n))
    A.setFromOptions()
    A.setPreallocationNNZ(5)

    Istart, Iend = A.getOwnershipRange()

    # --- Assemble matrix (5-point stencil) ---
    for Ii in range(Istart, Iend):
        i = Ii // n
        j = Ii - i * n

        cols = []
        vals = []

        if i > 0:
            cols.append(Ii - n); vals.append(-1.0)
        if i < m - 1:
            cols.append(Ii + n); vals.append(-1.0)
        if j > 0:
            cols.append(Ii - 1); vals.append(-1.0)
        if j < n - 1:
            cols.append(Ii + 1); vals.append(-1.0)

        cols.append(Ii); vals.append(4.0)
        A.setValues([Ii], cols, vals)

    A.assemblyBegin()
    A.assemblyEnd()
    A.setOption(PETSc.Mat.Option.SYMMETRIC, True)

    # --- Create vectors ---
    u = PETSc.Vec().create(comm=PETSc.COMM_WORLD)
    u.setSizes(m*n)
    u.setFromOptions()
    b = u.duplicate()
    x = u.duplicate()

    u.set(1.0)
    A.mult(u, b)

    # --- KSP solver ---
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setOperators(A, A)
    ksp.setTolerances(rtol=1.0e-2 / ((m + 1) * (n + 1)), atol=1e-50)
    ksp.setFromOptions()
    ksp.solve(b, x)

    # --- Compute error ---
    x_array = x.getArray().copy().reshape(m, n)
    x.axpy(-1.0, u)
    norm = x.norm(PETSc.NormType.NORM_2)
    its = ksp.getIterationNumber()

    ksp.destroy()
    u.destroy()
    x.destroy()
    b.destroy()
    A.destroy()

    return x_array, norm, its


def main():
    OptDB = PETSc.Options()
    m = OptDB.getInt('m', 8)
    n = OptDB.getInt('n', 7)

    x_array, norm, its = solve(m, n)
    PETSc.Sys.Print(f"Norm of error {norm:g} iterations {its}")



if __name__ == "__main__":
    main()