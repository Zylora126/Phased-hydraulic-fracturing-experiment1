"""Mechanics problem used by the fixed-stress inner loop: the matrix is reassembled and factorized only after the phase field changes.

The bilinear form of the momentum equation contains only g_star(v). alpha_star and the pressure are both on the right-hand side.
All fixed-stress iterations at the same phase field can therefore share one LU factorization, and each iteration assembles only the right-hand side.
The permeability and alpha depend on u_lag, so the pressure problem still uses an ordinary LinearProblem and is rebuilt every time.
"""
from __future__ import annotations

from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_matrix, assemble_vector, assign
from dolfinx.la.petsc import _ghost_update, _zero_vector
from petsc4py import PETSc


class FactoredProblem(LinearProblem):
    """LinearProblem for one form. The matrix is rebuilt only on the next solve after mark_stale().

    When the matrix is not rebuilt, its PETSc state is unchanged, KSP skips PCSetUp, and the previous factorization is reused.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stale = True
        self.factorizations = 0

    def mark_stale(self) -> None:
        self._stale = True

    def solve(self):
        if self._stale:
            self.A.zeroEntries()
            assemble_matrix(self.A, self.a, bcs=self.bcs)
            self.A.assemble()
            self._stale = False
            self.factorizations += 1
        _zero_vector(self.b)
        assemble_vector(self.b, self.L)
        apply_lifting(self.b, [self.a], bcs=[self.bcs])
        _ghost_update(self.b, PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)
        for bc in self.bcs:
            bc.set(self.b.array_w)
        self.solver.solve(self.b, self.x)
        _ghost_update(self.x, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
        assign(self.x, self.u)
        return self.u
