import unittest

import numpy as np

from functions import (
    analytical_eigenpairs, build_matrix, givens_coefs, givens_qr,
    implicit_qr_step, least_squares_method, order_and_align,
    qr_eigenpairs, tridiagonalize, wilkinson_shift,
)


## тесты
class TestLeastSquares(unittest.TestCase):
    def test_givens_coefs(self):
        c, s = givens_coefs(3, 4)
        self.assertAlmostEqual(c * 3 + s * 4, 5)
        self.assertAlmostEqual(-s * 3 + c * 4, 0)
        self.assertEqual(givens_coefs(0, 0), (1, 0))

    def test_givens_qr(self):
        A_hat = build_matrix(8, 0.1, 10)[:, :-1]
        x_0 = np.array([-1., -2., 3., -4., 5., -6., 7., -8., 9.])
        b = A_hat @ x_0
        R, y = givens_qr(A_hat, b)
        self.assertLess(np.max(np.abs(np.tril(R, -1))), 1e-12)
        self.assertLess(np.linalg.norm(R @ x_0 - y), 1e-12)
        self.assertLess(np.linalg.norm(least_squares_method(A_hat, b) - x_0), 1e-12)

    ## тест метода наименьших квадратов с известным решением
    def test_least_squares_method(self):
        A_test = np.array([[1., 0.], [0., 1.], [1., 1.]])
        b_test = np.array([1., 2., 4.])
        x_expected = np.array([4 / 3, 7 / 3])
        x_test = least_squares_method(A_test, b_test)
        self.assertLess(np.linalg.norm(x_test - x_expected), 1e-12)
        self.assertAlmostEqual(np.linalg.norm(A_test @ x_test - b_test), 1 / np.sqrt(3))


class TestEigenpairs(unittest.TestCase):
    ## Тест трехдиагонализации
    def test_tridiagonalize(self):
        for a in (3., 0.):
            with self.subTest(a=a):
                A = np.array([[4., a, 4.], [a, 2., 1.], [4., 1., 5.]])
                T, U = tridiagonalize(A)
                ## U^T * U = I ??
                self.assertLess(np.linalg.norm(U.T @ U - np.eye(3)), 1e-12)  ## frobenius
                ## U^T * A * U = T ??
                self.assertLess(np.linalg.norm(U.T @ A @ U - T), 1e-12)
                ## T = T^T ??
                self.assertLess(np.linalg.norm(T - T.T), 1e-12)
                self.assertLess(np.linalg.norm(np.tril(T, -2)), 1e-12)

    ## тест сдвига Вилкинсона
    def test_wilkinson_shift(self):
        T = np.array([[3., 2.], [2., 2.]])
        self.assertAlmostEqual(wilkinson_shift(T, 1), (5 - np.sqrt(17)) / 2)  ##0.438447
        T = np.array([[5., 2.], [2., 5.]])
        self.assertAlmostEqual(wilkinson_shift(T, 1), 3)  ##3

    ## тест неявного QR
    def test_implicit_qr_step(self):
        T = np.array([[4., 1., 0.], [1., 3., 2.], [0., 2., 2.]])
        A = T.copy()
        Z = np.eye(3)
        implicit_qr_step(T, Z, 0, 2)
        self.assertAlmostEqual(T[2, 1], -0.095699994351, places=10)
        self.assertLess(np.linalg.norm(Z.T @ Z - np.eye(3)), 1e-12)
        self.assertLess(np.linalg.norm(Z.T @ A @ Z - T), 1e-12)
        self.assertLess(np.linalg.norm(T - T.T), 1e-12)
        self.assertLess(np.linalg.norm(np.tril(T, -2)), 1e-12)

    def test_diagonal_matrix(self):
        A = np.diag([3., 1., 2.])
        values, Z, sweeps = qr_eigenpairs(A)
        self.assertEqual(sweeps, 0)
        self.assertTrue(np.array_equal(values, np.diag(A)))
        self.assertTrue(np.array_equal(Z, np.eye(3)))

    def test_qr_eigenpairs(self):
        values0, Z0 = analytical_eigenpairs(10)
        for eps in (0., 1e-1, 1e-3, 1e-6):
            with self.subTest(eps=eps):
                A = build_matrix(8, eps, 10)
                values, Z, _ = qr_eigenpairs(A)
                self.assertLess(np.linalg.norm(A @ Z - Z * values), 1e-11)
                self.assertLess(np.linalg.norm(Z.T @ Z - np.eye(10)), 1e-11)
                values, Z = order_and_align(values, Z, Z0)
                expected, vectors = values0, Z0
                if eps:
                    expected, vectors = order_and_align(*np.linalg.eigh(A), Z0)
                self.assertLess(np.max(np.abs(values - expected)), 1e-11)
                self.assertLess(np.max(np.linalg.norm(Z - vectors, axis=0)), 1e-11)


if __name__ == "__main__":
    unittest.main()
