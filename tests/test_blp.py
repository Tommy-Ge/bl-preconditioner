import numpy as np
import pytest
import scipy.sparse.linalg as sla

from blp import oned
from blp.experiments import PAPER_T1
from blp.krylov import fgmres
from blp.precond import boundary_layer, downstream_gs, split_stencil
from blp.twod import PROBLEMS, assemble, partition


def test_fgmres_solves_random_nonsymmetric_system():
    rng = np.random.default_rng(0)
    A = np.eye(60) * 4 + rng.standard_normal((60, 60)) * 0.3
    b = rng.standard_normal(60)
    for norm in ("2", "inf"):
        res = fgmres(A, b, tol=1e-10, norm=norm, restart=15)
        assert res.converged
        assert np.allclose(A @ res.x, b, atol=1e-8)


def test_1d_table1_matches_paper_where_the_mesh_is_uniform():
    # For eps = 1 and 0.1 tau = 1/2, i.e. the mesh is uniform and nothing is ambiguous.
    for eps in (1.0, 0.1):
        ours = [oned.error_vs_reference(N, eps) for N in (128, 256)]
        assert np.allclose(ours, PAPER_T1[eps][:2], rtol=2e-3)


def test_1d_table1_within_two_percent_for_small_eps():
    ours = oned.error_vs_reference(128, 1e-6)
    assert ours == pytest.approx(PAPER_T1[1e-6][0], rel=0.02)


def test_1d_preconditioner_structure_and_unit_eigenvalues():
    N, eps = 64, 1e-5
    A, _ = oned.assemble(oned.shishkin(N, eps), eps)
    M = oned.bl_preconditioner(A, N)
    D = (A - M).tocoo()
    # only entries A[k, k-1] with k-1 >= N/2 (both in I) are dropped
    assert np.all(D.row - D.col == 1) and np.all(D.col >= N // 2)
    lam = np.linalg.eigvals(np.linalg.solve(M.toarray(), A.toarray()))
    assert np.sum(np.abs(lam - 1) < 1e-8) >= N // 2  # Theorem 2: at least N_L unit eigenvalues


def test_2d_manufactured_solution_and_first_order_error():
    for pn in ("A", "B"):
        errs = []
        for N in (32, 64):
            A, b, u, _ = assemble(PROBLEMS[pn], N, 1e-6)
            assert np.all(np.isfinite(b))
            errs.append(np.max(np.abs(sla.spsolve(A.tocsc(), b) - u)))
        assert errs[1] < errs[0] / 1.4  # roughly N^-1 ln N


def test_2d_stencil_split_reassembles():
    A, _, _, _ = assemble(PROBLEMS["B"], 16, 1e-4)
    st = split_stencil(A, 15)
    assert abs(sum(st.values()) - A).max() == 0


def test_partition_covers_unknowns():
    P = partition(16)
    allidx = np.sort(np.concatenate(list(P.values())))
    assert np.array_equal(allidx, np.arange(15 * 15))
    assert len(P["C"]) == 64


@pytest.mark.parametrize("corner", ["lu", "amg"])
def test_bl_preconditioner_converges_in_few_iterations(corner):
    N = 64
    A, b, u, _ = assemble(PROBLEMS["B"], N, 1e-7)
    M, _, _ = boundary_layer(A, N, corner=corner)
    res = fgmres(A, b, M, tol=10 * np.log(N) / N)
    assert res.converged and res.iters <= 3


def test_bl_with_exact_blocks_equals_A_when_eps_tiny():
    # With eps -> 0 the dropped couplings vanish relative to the kept ones: M^{-1}A -> I.
    N = 32
    A, _, _, _ = assemble(PROBLEMS["B"], N, 1e-10)
    M, _, _ = boundary_layer(A, N, corner="lu")
    Ad = A.toarray()
    MinvA = np.column_stack([M(Ad[:, j]) for j in range(Ad.shape[0])])
    assert np.max(np.abs(np.linalg.eigvals(MinvA) - 1)) < 1e-3


def test_downstream_gs_is_upper_triangular():
    A, _, _, _ = assemble(PROBLEMS["B"], 16, 1e-4)
    solve, _, _ = downstream_gs(A, 16)
    r = np.random.default_rng(1).standard_normal(A.shape[0])
    z = solve(r)
    st = split_stencil(A, 15)
    assert np.allclose((st["C"] + st["E"] + st["N"]) @ z, r)
