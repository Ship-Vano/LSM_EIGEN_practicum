import numpy as np

from functions import (
    analytical_eigenpairs, build_matrix, least_squares_method,
    order_and_align, qr_eigenpairs,
)

## автор: Шаманов Иван, ФН2-31М
## задача: QR-разложение на основе вращений Гивенса
def main1() -> None:
    N = 10 ## размерность задачи
    N_var = 8 ## номер варианта
    epsilon = 1e-1 ## погрешность
    A = build_matrix(dim=N, eps=epsilon, variant=N_var)
    print(A)
    A_hat = A[:, :-1]
    x_0 = np.array([-1, -2, 3, -4, 5, -6, 7, -8, 9], dtype=float) ## начальное приближение
    b = A_hat @ x_0 ## строим правую часть
    print("b =", b)

    x = least_squares_method(A_hat, b)
    relative_error = np.linalg.norm(x - x_0) / np.linalg.norm(x_0)
    residual_norm = np.linalg.norm(A_hat @ x - b)
    print("Исходный вектор x_0 =", x_0)
    print("Найденное решение x =", x)
    print(f"Относительная ошибка = {relative_error:.6e}")
    print(f"Норма невязки = {residual_norm:.6e}")


def main2() -> None:
    """Собственные значения и векторы для трёх возмущений матрицы."""
    n = 10
    variant = 8
    epsilons = (1e-1, 1e-3, 1e-6)
    values0, vectors0 = analytical_eigenpairs(n)
    changes = []

    print("Расчёт неявным QR-алгоритмом")
    np.set_printoptions(precision=12, linewidth=170)

    for eps in epsilons:
        print(f"\nepsilon = {eps:.0e}")
        A = build_matrix(variant=variant, eps=eps, dim=n)
        values, vectors, sweeps = qr_eigenpairs(A)
        values, vectors = order_and_align(values, vectors, vectors0)
        print(f"Проходов QR = {sweeps}")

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
    main1()
    main2()
