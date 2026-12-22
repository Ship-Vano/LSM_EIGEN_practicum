"""Отдельный запуск спектральной задачи и контрольного расчёта."""

import argparse

import numpy as np

from functions import (
    analytical_eigenpairs, build_matrix, givens_coefs, implicit_qr_step,
    order_and_align, qr_eigenpairs, tridiagonalize, wilkinson_shift,
)


def main():
    parser = argparse.ArgumentParser(description="Спектральная задача, вариант 8")
    parser.add_argument("--reference", action="store_true",
                        help="контрольный расчёт через numpy.linalg.eigh")
    args = parser.parse_args()

    n = 10
    variant = 8
    epsilons = (1e-1, 1e-3, 1e-6)
    values0, vectors0 = analytical_eigenpairs(n)
    changes = []

    if args.reference:
        print("Контрольный расчёт NumPy (eigh)")
    else:
        print("Расчёт неявным QR-алгоритмом")
    np.set_printoptions(precision=12, linewidth=170)

    for eps in epsilons:
        print(f"\nepsilon = {eps:.0e}")
        A = build_matrix(variant=variant, eps=eps, dim=n)
        reference_values, reference_vectors = np.linalg.eigh(A)
        reference_values, reference_vectors = order_and_align(
            reference_values, reference_vectors, vectors0
        )

        if args.reference:
            values, vectors = reference_values, reference_vectors
        else:
            values, vectors, sweeps = qr_eigenpairs(A)
            values, vectors = order_and_align(values, vectors, vectors0)
            print(f"Проходов QR = {sweeps}")
            print(f"Макс. отличие lambda от NumPy: "
                    f"{np.max(np.abs(values - reference_values)):.3e}")
            print(f"Макс. отличие вектора от NumPy: "
                    f"{np.max(np.linalg.norm(vectors - reference_vectors, axis=0)):.3e}")

        value_changes = np.abs(values - values0)
        vector_changes = np.linalg.norm(vectors - vectors0, axis=0)
        changes.append((value_changes, vector_changes))

        residuals = np.linalg.norm(A @ vectors - vectors * values, axis=0)
        orthogonality = np.linalg.norm(np.dot(vectors.T, vectors) - np.eye(n), ord="fro")

        print("Собственные значения =", values)
        print("Собственные векторы (столбцы):\n", vectors)
        print(f"Макс. невязка собственной пары = {np.max(residuals):.3e}")
        print(f"Отклонение Z.T @ Z от I = {orthogonality:.3e}")

    print("\nСводная таблица отклонений собственных пар от A0")
    header = "| j |"
    for eps in epsilons:
        header += f" dl ({eps:.0e}) | dz ({eps:.0e}) |"
    print(header)
    print("|" + "---:|" * (1 + 2 * len(epsilons)))
    for j in range(n):
        row = f"| {j + 1} |"
        for value_changes, vector_changes in changes:
            row += f" {value_changes[j]:.8e} | {vector_changes[j]:.8e} |"
        print(row)


if __name__ == "__main__":
    main()
