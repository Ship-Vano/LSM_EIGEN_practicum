import numpy as np


def least_squares_method(mtrx, rght):
    R, y = givens_qr(mtrx, rght)
    n = mtrx.shape[1] ## размерность исходной матрицы
    x = back_subst(R[:n, :], y[:n]) ## обрезаем нулевые компоненты
    return x

## обратная подстановка, mtrx - верхнетреугольная
def back_subst(mtrx, rght):
    n = mtrx.shape[0]
    ans = np.zeros(n, dtype=float)
    ## из последней строки находим последнюю компоненту неизвестного вектора
    for i in range(n - 1, -1, -1):
        if mtrx[i, i] == 0:
            raise ValueError("Нулевой элемент на диагонали матрицы")
        ## элементы строки i справа от диагонали * уже найденные компоненты x справа от x[i]
        total = mtrx[i, i + 1:] @ ans[i + 1:] ##вычисляет сумму уже найденных компонент в текущей строке
        ans[i] = (rght[i] - total) / mtrx[i, i]
    return ans

## вращение Гивенса
def givens_qr(mtrx, rght):
    R = mtrx.astype(float)
    y = rght.astype(float)
    n = R.shape[0] ## число строк
    m = R.shape[1] ## число столбцов
    
    for j in range(m):
        for i in range(n-1, j, -1):
            c, s = givens_coefs(R[i-1, j], R[i, j]) ## коэфы для вращения
            upper = R[i-1, :].copy()
            lower = R[i, :].copy()
            ## обновляем строки (вращаем)
            R[i-1, :] =  c * upper + s * lower
            R[i, :]   = -s * upper + c * lower
            ## обновляем компоненты правой части 
            yold_up  = y[i-1]
            yold_low = y[i]
            y[i-1] = c * yold_up + s * yold_low
            y[i]   = -s * yold_up + c * yold_low
            
    return R, y

def givens_coefs(a, b):
    """ Коэффициенты для матрицы вращения G = [[c, s], [-s, c]]"""
    rho = np.hypot(a,b)
    if rho == 0:
    ##      c      s    
        return 1, 0
    ##      c      s
    return a/rho, b/rho
    
def hello_world() -> str:
    """Return a greeting for the startup check."""
    return "Hello, world!"


### построение матрицы из условия
def build_matrix(variant: int, eps: float, dim: int) -> np.ndarray:
    """Построить матрицу A из условия задания."""
    c = variant / (variant + 1) * eps
    indices = np.arange(1, dim + 1)
    #print(indices)
    rows = indices[:, None] ## столбец
    columns = indices[None, :] ## строка 

    a = c / (rows + columns)
    a[np.abs(rows - columns) == 1] -= 1.0
    np.fill_diagonal(a, 2.0)
    return a


##### функции для 2го задания
def tridiagonalize(A):
    """Вернуть трёхдиагональную T и ортогональную U, где T = U.T @ A @ U."""
    n = A.shape[0]    
    T = A.astype(float)
    U = np.eye(n)
    
    for k in range(n-2):
        w = T[k+1:, k].copy()
        if np.all(w[1:] == 0): continue
        ## вычисляем норму и \alpha
        rho = np.sqrt(w.dot(w))
        #alpha = - np.sign(w[0]) * rho ##np.sign(0) возвращает ноль :((
        alpha = -rho if w[0] >= 0 else rho
        ## формируем нормированный вектор Хаусхолдера
        u = w.copy()
        u[0] -= alpha
        v = u/np.sqrt(u.dot(u))
        ##матрица  отражения Хаусхолдера
        P = np.eye(n-k-1) - 2 * np.outer(v, v)
        ##встраиваем отражение в полную матрицу
        H = np.eye(n)
        H[k+1:, k+1:] = P
        ## выполняем ортогональное подобие
        T = H @ T @ H
        U = U@H
    
    return T, U

def wilkinson_shift(T, hi):
    """Вычислить сдвиг по последнему блоку 2×2 активной части T."""
    # hi - индекс последней строки активной части матрицы
    a = T[hi - 1, hi - 1] ## предпоследний диагональный элемент активного блока
    d = T[hi, hi] ## последний диагональный элемент активного блока
    beta = T[hi, hi-1] ## последний поддиагональный элемент активного блока
    
    if beta == 0:
        return d
    
    delta = (a-d)/2
    
    sign = -1 if delta < 0 else 1
    
    # rho = np.sqrt(delta*delta + beta*beta)
    rho = np.hypot(delta, beta)
    
    mu = d - sign * beta*beta / (abs(delta) + rho)
    
    return mu

def implicit_qr_step(T, Z, lo, hi):
    """Выполним один неявный QR-проход по индексам lo..hi включительно.
    T и Z изменяются на месте. Z накапливает ортогональные преобразования.
    """
    # вычисляем сдвиг
    mu = wilkinson_shift(T, hi)
    
    ## формируем первую пару элементов
    x = T[lo, lo] - mu
    y = T[lo+1, lo]
    
    for k in range(lo, hi):
        # коэф-ты вращения
        c, s = givens_coefs(x,y)
        # вращаем строки T (левое умножение G*T)
        upper = T[k, :].copy() #Скопировать строки k и k+1 матрицы T
        lower = T[k+1, :].copy()
        T[k,:] = c * upper + s * lower 
        T[k+1, :] = -s * upper + c * lower
        #вращаем столбцы T (правое умножение G*T*G^T)
        left = T[:,k].copy() #Скопировать столбцы k и k+1 матрицы T
        right = T[:, k+1].copy()
        T[:,k] = c*left + s*right
        T[:, k+1] = -s*left + c*right
        # накапливаем собственные векторы (Z*G^T)
        left = Z[:,k].copy() #Скопировать столбцы k и k+1 матрицы Z
        right = Z[:, k+1].copy()
        Z[:,k] = c*left + s*right
        Z[:, k+1] = -s*left + c*right
        ## вытеснение "выступа"
        if k+1 < hi:
            x = T[k+1, k]
            y = T[k+2, k] ## появившийся "выступ"; надо обнулить на след итерации

def qr_eigenpairs(A, tol=1e-14, max_sweeps=1000):
    """Вернём собственные значения, матрицу собственных векторов и число проходов.

    Значения - массив размера (n,), векторы - столбцы массива (n, n).
    """
    n = A.shape[0]
    T, U = tridiagonalize(A)
    Z = U.copy()

    hi = n-1   #последний активный индекс
    sweeps = 0 #счетчик qr-проходов

    while hi > 0:
        lo = 0 #активный блок начинается с первой строки.
        #поиск границы активного блока
        for i in range(hi, 0, -1):
            #сравниваем поддиагональный элемент с масштабом двух соседних диагональных элементов
            if abs(T[i, i-1]) <= tol * (abs(T[i-1, i-1]) + abs(T[i, i])):
                T[i, i-1] = 0.0
                T[i-1, i] = 0.0
                lo = i
                break
        # Отделение найденного собственного значения
        if lo == hi:
            hi -= 1
            continue
        # проверка сходимости
        if sweeps >= max_sweeps:
            raise RuntimeError("QR-алгоритм не сошелся")
        #Один неявный QR-проход
        implicit_qr_step(T, Z, lo, hi)
        sweeps += 1

    return np.diag(T).copy(), Z, sweeps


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
