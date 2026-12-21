"""Каркас второй части. Формулы, порядок реализации и проверки — в PART2_GUIDE.md."""

import argparse

import numpy as np

from functions import build_matrix


def tridiagonalize(A):
    """Вернуть трёхдиагональную T и ортогональную U, где T = U.T @ A @ U."""
    raise NotImplementedError("Шаг 1: реализуйте отражения Хаусхолдера")


def wilkinson_shift(T, hi):
    """Вычислить сдвиг по последнему блоку 2×2 активной части T."""
    raise NotImplementedError("Шаг 2: реализуйте сдвиг Уилкинсона")


def implicit_qr_step(T, Z, lo, hi):
    """Выполнить один неявный QR-проход по индексам lo..hi включительно.

    T и Z изменяются на месте. Z накапливает ортогональные преобразования.
    """
    raise NotImplementedError("Шаг 3: реализуйте последовательность вращений Гивенса")


def qr_eigenpairs(A, tol=1e-14, max_sweeps=1000):
    """Вернуть собственные значения, матрицу собственных векторов и число проходов.

    Значения — массив размера (n,), векторы — столбцы массива (n, n).
    """
    raise NotImplementedError("Шаг 4: объедините приведение, QR-проходы и дефляцию")


def analytical_eigenpairs(n):
    """Аналитические собственные пары исходной матрицы A0."""
    indices = np.arange(1, n + 1)
    values = 2 * (1 - np.cos(np.pi * indices / (n + 1)))
    vectors = np.sqrt(2 / (n + 1)) * np.sin(
        np.pi * indices[:, None] * indices[None, :] / (n + 1)
    )
    return values, vectors


def order_and_align(values, vectors, vectors0):
    """Упорядочить пары по lambda, нормировать векторы и согласовать их знаки с A0."""
    order = np.argsort(values)
    values = np.asarray(values, dtype=float)[order]
    vectors = np.asarray(vectors, dtype=float)[:, order].copy()

    for j in range(len(values)):
        length = np.linalg.norm(vectors[:, j])
        if length == 0:
            raise ValueError(f"Нулевой собственный вектор {j + 1}")
        vectors[:, j] /= length
        if vectors[:, j] @ vectors0[:, j] < 0:
            vectors[:, j] *= -1

    return values, vectors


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
