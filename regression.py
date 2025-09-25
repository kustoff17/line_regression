import numpy as np


def linear_regression(X, y):

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float).reshape(-1)

    # Добавим столбец единиц для свободного члена
    X_b = np.c_[np.ones((X.shape[0], 1)), X]

    # коэффициенты модели
    betas = np.linalg.inv(X_b.T @ X_b) @ (X_b.T @ y)
    return betas


# Проверка
X = np.random.rand(5, 5)  # матрица признаков 5×5
while (np.linalg.det(X) == 0):
    X = np.random.rand(5, 5)

y = np.random.rand(5)  # вектор ответов
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        print(X[i, j], end = " ")
    print()

betas = linear_regression(X, y)
print("Коэффициенты:", betas)
