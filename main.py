import numpy as np

from functions import *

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

    ## тесты
    # c, s = givens_coefs(3, 4)
    # print(c * 3 + s * 4, -s * 3 + c * 4)
    # R, y = givens_qr(A_hat, b)
    # print("R =\n", R)
    # print("Максимум под диагональю =", np.max(np.abs(np.tril(R, -1))))

    ## тест метода наименьших квадратов с известным решением
    # A_test = np.array([[1., 0.], [0., 1.], [1., 1.]])
    # b_test = np.array([1., 2., 4.])
    # x_expected = np.array([4 / 3, 7 / 3])
    # x_test = least_squares_method(A_test, b_test, N_var)
    # print("Тест МНК: вычисленное решение =", x_test)
    # print("Тест МНК: ожидаемое решение =", x_expected)
    # print("Тест МНК: норма невязки =", np.linalg.norm(A_test @ x_test - b_test))
    # print("Тест МНК пройден =", np.allclose(x_test, x_expected))

def main2() -> None:
    
    # ## Тест трехдиагонализации
    # A = np.array([
    # [4., 3., 4.],
    # [3., 2., 1.],
    # [4., 1., 5.]
    # ])
    # T, U = tridiagonalize(A)
    # print("T =\n", T)
    # print("U =\n", U)
    # ## U^T * U = I ??
    # print("Ортогональность U:", np.linalg.norm(U.T @ U - np.eye(3))) ## frobenius
    # ## U^T * A * U = T ??
    # print("Подобие:", np.linalg.norm(U.T @ A @ U - T))
    # ## T = T^T ??
    #print("Симметричность T:", np.linalg.norm(T - T.T))
    
    # ## тест сдвига Вилкинсона
    # T = np.array([
    #     [3., 2.],
    #     [2., 2.]
    # ])
    # ##0.438447
    # print(wilkinson_shift(T, 1))
    
    # T = np.array([
    #     [5., 2.],
    #     [2., 5.]
    # ])
    # ##3
    # print(wilkinson_shift(T, 1))
    
    T = np.array([
        [4., 1., 0.],
        [1., 3., 2.],
        [0., 2., 2.]
    ])

    A = T.copy()
    Z = np.eye(3)

    implicit_qr_step(T, Z, 0, 2)

    print("T =\n", T)
    print("Z =\n", Z)
    print("Ортогональность Z:", np.linalg.norm(Z.T @ Z - np.eye(3)))
    print("Подобие:", np.linalg.norm(Z.T @ A @ Z - T))
    print("Симметричность T:", np.linalg.norm(T - T.T))
    print("Трехдиагональность:", np.linalg.norm(np.tril(T, -2)))
    
if __name__ == "__main__":
    #main1()
    main2()
