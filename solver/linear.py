"""固定应力内层用的力学问题：矩阵只在相场变化后重新组装和分解。

动量方程的双线性形式只含 g_star(v)；α_star 和压力都在右端。
所以同一相场下的所有固定应力迭代可以共用一次 LU 分解，每次只组装右端。
渗透率和 α 随 u_lag 变化，压力问题仍用普通 LinearProblem 每次重组。
"""
from __future__ import annotations

from dolfinx.fem.petsc import LinearProblem, apply_lifting, assemble_matrix, assemble_vector, assign
from dolfinx.la.petsc import _ghost_update, _zero_vector
from petsc4py import PETSc


class FactoredProblem(LinearProblem):
    """单个形式的 LinearProblem。mark_stale() 之后的下一次 solve 才重组矩阵。

    矩阵不重组时其 PETSc 状态不变，KSP 跳过 PCSetUp，沿用上一次的分解。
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
