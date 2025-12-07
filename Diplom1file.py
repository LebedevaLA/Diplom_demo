import numpy as np
from numpy import array
from scipy.optimize import basinhopping
from numpy import cos
from numpy import sin
from numpy import pi
from numpy import e as exp
from numpy import sqrt
from itertools import product
import numpy
from numpy import inf
from numpy import sqrt
from numpy import delete
from scipy.stats import kstest, norm
import matplotlib.pyplot as plt
import pandas as pd
import json
from scipy.stats import qmc
from multiprocessing import Pool
import functools
import hashlib
from numba import jit

distributions = {
    "Нормальное": 'norm',
    "Равномерное": 'uniform',
    "Экспоненциальное": 'expon',
    "Гамма": 'gamma',
    "Бета": 'beta',
    "Хи-квадрат": 'chi2',
    "Стьюдента (t)": 't',
    "Логнормальное": 'lognorm',
    "Вейбулла": 'weibull_min',
    "Коши": 'cauchy',
    "Парето": 'pareto',
    "Лапласа": 'laplace',
    "Логистическое": 'logistic',
    "Рэлея": 'rayleigh'
}


def AckleyFunction(params, x):  # -20.0 -0.2 20 r_min, r_max = -5.0, 5.0
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    # Сумма квадратов по осям для каждой точки
    sum_sq = numpy.einsum('ij,ij->i', x_array, x_array)
    # Сумма косинусов
    sum_cos = numpy.sum(numpy.cos(2 * pi * x_array), axis=1)

    n = x_array.shape[1]
    term1 = param1 * numpy.exp(param2 * numpy.sqrt((1/n) * sum_sq))
    term2 = numpy.exp((1/n) * sum_cos)

    return term1 - term2 + exp(1) + param3


def GriewankFunction(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    # Сумма квадратов
    sum_sq = numpy.einsum('ij,ij->i', x_array, x_array)

    # Произведение косинусов
    indices = numpy.arange(1, x_array.shape[1] + 1)
    cos_terms = numpy.cos(x_array / numpy.sqrt(indices))
    cos_product = numpy.prod(cos_terms, axis=1)

    return 1 + param1 * sum_sq / 4000 - param3 * cos_product - param2


def Himmelblau(params, x):  # -11 -7 r_min, r_max = -5.0, 5.0
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    term1 = (x_array[:, 0]**2 + x_array[:, 1] - param1)**2
    term2 = (x_array[:, 0] + x_array[:, 1]**2 - param2)**2

    return term1 + term2 + param3


def WaveFunction(params, x):  # Σᵢ [exp(-sin²(3xᵢ) + 0.01·xᵢ²)] 3, 0.01, 0
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sin_terms = numpy.sin(param1 * x_array)
    term1 = numpy.exp(-sin_terms**2)
    term2 = param2 * x_array**2

    return numpy.sum(term1 + term2 + param3, axis=1)


def NoisySineFunction(params, x):  # Σᵢ [sin(xᵢ) + sin(3xᵢ) + 0.1·xᵢ²]
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    term1 = numpy.sin(param3 * x_array)
    term2 = numpy.sin(param1 * x_array)
    term3 = param2 * x_array**2

    return numpy.sum(term1 + term2 + term3, axis=1)


def RastriginFunction(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)
    n = x_array.shape[1]

    shifted_x = x_array - param3
    sum_terms = numpy.sum(shifted_x**2 - param1 *
                          numpy.cos(2 * pi * shifted_x), axis=1)

    return param2 * (param1 * n + sum_terms)


def TrigonometricFunction(params, x):
    param1, param2, param3 = params  # 8 7 0.9
    x_array = numpy.asarray(x)

    shifted_x = x_array - param3
    term1 = param1 * numpy.sin(param2 * shifted_x)**2
    term2 = 6 * numpy.sin(14 * shifted_x)**2
    term3 = shifted_x**2

    return numpy.sum(term1 + term2 + term3, axis=1)


def NoisySphere(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_sq = numpy.einsum('ij,ij->i', x_array, x_array)
    return param3 + param1 * param2 * sum_sq


def NoisyAckleyFunction(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_sq = numpy.einsum('ij,ij->i', x_array, x_array)
    sum_cos = numpy.sum(numpy.cos(2 * pi * x_array), axis=1)

    n = x_array.shape[1]
    term1 = param1 * numpy.exp(param2 * numpy.sqrt((1/n) * sum_sq))
    term2 = numpy.exp((1/n) * sum_cos)

    return term1 - term2 + exp(1) + param3 + 0.08


def NoisyRastrigin(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)
    n = x_array.shape[1]

    shifted_x = x_array - param3
    sum_terms = numpy.sum(shifted_x**2 - param1 *
                          numpy.cos(2 * pi * shifted_x), axis=1)

    return param2 * (param1 * n + sum_terms) + 0.08


def NoisyRosenbrock(params, x):  # Σᵢ [100·(xᵢ₊₁ - xᵢ²)² + (1 - xᵢ)²] + ε
    param1, param2, param3 = params  # 100 1 0.08
    x_array = numpy.asarray(x)

    # Для всех точек кроме последней
    term1 = param1 * (x_array[:, 1:] - x_array[:, :-1]**2)**2
    term2 = (param2 - x_array[:, :-1])**2

    # Суммируем по измерениям
    sum_terms = numpy.sum(term1 + term2, axis=1)

    return sum_terms + param3


def Tablet(params, x):  # 10⁶ · x₀² + ∑ᵢ₌₁ⁿ⁻¹ xᵢ²
    param1, param2, param3 = params  # 100 1 0.08
    x_array = numpy.asarray(x)

    term1 = 1000000 * x_array[:, 0]**2 * param2
    term2 = param1 * numpy.sum(x_array[:, 1:]**2, axis=1)

    return term1 + term2 + param3


def Valley(params, x):  # 10⁴ · (x₀² + x₁²) + ∑ᵢ₌₂ⁿ⁻¹ xᵢ²
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    term1 = 10000 * param2 * (x_array[:, 0]**2 + x_array[:, 1]**2)
    term2 = param1 * numpy.sum(x_array[:, 2:]**2, axis=1)

    return term1 + term2 + param3


def Zigzag(params, x):  # (x₀ - 1)² + 10⁴ · ∑ᵢ₌₀ⁿ⁻₂ (xᵢ₊₁ - xᵢ²)²
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    term1 = param2 * (x_array[:, 0] - 1)**2
    term2 = param1 * \
        numpy.sum((x_array[:, 1:] - x_array[:, :-1]**2)**2, axis=1)

    return term1 + term2 + param3


def Corridor(params, x):  # 100 * (x₀² + Σᵢ₌₁ⁿ⁻¹ xᵢ²) + Πᵢ₌₁ⁿ⁻¹ xᵢ²
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    term1 = param1 * (x_array[:, 0]**2 * param2 +
                      numpy.sum(x_array[:, 1:-1]**2, axis=1))
    term2 = numpy.prod(x_array[:, 1:-1]**2, axis=1)

    return term1 + term2 + param3


def Sphere(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_sq = numpy.einsum('ij,ij->i', x_array, x_array)
    return sum_sq * param1 * param2 * param3


def Cubic(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_cube = numpy.sum(x_array**3, axis=1)
    return sum_cube * param1 * param2 * param3


def ExponentialBowl(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_terms = numpy.sum(numpy.exp(x_array) - x_array - param1, axis=1)
    return sum_terms + param2 + param3


def SmoothSquare(params, x):  # f(x) = Σ[i=1..n] (xᵢ² + sin(xᵢ))
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    sum_terms = numpy.sum(param3 * x_array**2 +
                          numpy.sin(x_array) + param1, axis=1)
    return sum_terms + param2


def Stab_Tanga(params, x):
    param1, param2, param3 = params
    x_array = numpy.asarray(x)

    if x_array.ndim == 1:
        x_array = x_array.reshape(1, -1)

    # Проще и понятнее:
    # Сумма квадратов для каждой точки
    x_powers = numpy.sum(x_array**2, axis=1)
    x4_sums = x_powers**2                     # Квадрат суммы квадратов
    # Сумма координат для каждой точки
    x1_sums = numpy.sum(x_array, axis=1)

    results = x4_sums - 16 * x_powers * param1 + 5 * x1_sums * param2
    return results * param3 / 2


# ИЗМЕНЕНО: Добавлен словарь конфигураций для всех функций
FUNCTIONS_CONFIG = {
    # Функции с особыми параметрами
    "Tablet": {
        "func": Tablet,
        "params": [100, 1, 0.08],
        "initial_guess": [30, -3, 0]
    },
    "NoisyRosenbrock": {
        "func": NoisyRosenbrock,
        "params": [100, 1, 0.08],
        "initial_guess": [30, -3, 0]
    },
    "TrigonometricFunction": {
        "func": TrigonometricFunction,
        "params": [8, 7, 0.9],
        "initial_guess": [0, 0, 5]
    },
    "Himmelblau": {
        "func": Himmelblau,
        "params": [-11, -7, 0],
        "initial_guess": [3, 4, 3]
    },
    "AckleyFunction": {
        "func": AckleyFunction,
        "params": [-20.0, -0.2, 20],
        "initial_guess": [-3, 2, 5]
    },
    "WaveFunction": {
        "func": WaveFunction,
        "params": [3, 0.01, 0],
        "initial_guess": [-3, 1, 5]
    },
    # Функции с параметрами по умолчанию
    "GriewankFunction": {
        "func": GriewankFunction,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "NoisySineFunction": {
        "func": NoisySineFunction,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "RastriginFunction": {
        "func": RastriginFunction,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "NoisySphere": {
        "func": NoisySphere,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "NoisyAckleyFunction": {
        "func": NoisyAckleyFunction,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "NoisyRastrigin": {
        "func": NoisyRastrigin,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Valley": {
        "func": Valley,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Zigzag": {
        "func": Zigzag,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Corridor": {
        "func": Corridor,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Sphere": {
        "func": Sphere,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Cubic": {
        "func": Cubic,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "ExponentialBowl": {
        "func": ExponentialBowl,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "SmoothSquare": {
        "func": SmoothSquare,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    },
    "Stab_Tanga": {
        "func": Stab_Tanga,
        "params": [1.2, 1.5, 2],
        "initial_guess": [0.3, 0.1, 6]
    }
}


def save_results_to_txt(best_params, results, filename):
    """Сохраняет результаты подбора гиперпараметров в текстовый файл."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=== Лучшие параметры ===\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
        f.write("\n=== 5% лучших результатов (отсортированы по ошибке) ===\n")
        f.write("\n{:<10} {:<20} {:<20} {:<15} {:<15} {:<15}\n".format(
            "Ошибка",  "Параметры", "Гиперпараметры", "Количество вычислений", "Количество вызовов total_res", "Количество точек"))
        f.write("-"*70 + "\n")
        for result in results:
            error, res, config, counterf, nfev, count = result
            params_str = ", ".join([f"{x:.6f}" for x in res])
            config_str = ", ".join([
                f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in config.items()
            ])
            f.write("{:<10.4f} {:<20}  {:<20} {:<15} {:<15} {:<15}\n".format(
                float(error), params_str, config_str, counterf, nfev, count
            ))
        f.write("\n=== Конец результатов ===")


def process_single_configuration(args):
    """Обрабатывает одну конфигурацию гиперпараметров"""
    # Преобразуем точку в реальные параметры
    sample, x, params, func, distribution, param_bounds = args
    config = {
        'min_point': int(sample[0] * (param_bounds['min_point'][1] - param_bounds['min_point'][0]) + param_bounds['min_point'][0]),
        'step': int(sample[1] * (param_bounds['step'][1] - param_bounds['step'][0]) + param_bounds['step'][0]),
        'coeff': round(sample[2] * (param_bounds['coeff'][1] - param_bounds['coeff'][0]) + param_bounds['coeff'][0], 1),
        'stable_iterations': int(sample[3] * (param_bounds['stable_iterations'][1] - param_bounds['stable_iterations'][0]) + param_bounds['stable_iterations'][0])
    }

    problem = Model_for_search_optimized(
        x=x,
        params=params,
        **config,
        func=func,
        delt=1,
        rasp=distribution
    )
    problem.calc_and_save_func()

    res = basinhopping(problem.total_residual_optimized,
                       [0.3, 0.1, 6], niter=10, seed=0)
    param_error = numpy.mean(numpy.abs(res.x - params))

    return (param_error, res.x, config, problem.counter, res.nfev, len(problem.get_x()))


# ИЗМЕНЕНО: Добавлен параметр func_name для формирования имени файла
def hyperparameter_tuning(x, params, func, func_name, distribution, nfev):
    """Подбор гиперпараметров для конкретной функции"""
    n_points = len(x)
    param_bounds = {
        'min_point': (0.1*n_points, 0.7*n_points),
        'step': (10, 60),
        'coeff': (0.1, 0.9),
        'stable_iterations': (0.1*nfev, 0.7*nfev)
    }
    # Генерация точек Соболя (используем степень 2)
    sampler = qmc.Sobol(d=len(param_bounds), scramble=True)
    # Предлагалось уменьшить количество рассматриваемых конфигураций
    samples = sampler.random(256)

    best_params = None
    best_error = float('inf')
    results = []

    # Распараллеливание обработки конфигураций
    with Pool(processes=4) as pool:  # 4 ядра
        process_args = [(sample, x, params, func, distribution,
                         param_bounds) for sample in samples]
        # pool.imap() - выполняет функцию rocess_single_configuration для каждого элемента параллельно
        results = list(pool.imap(process_single_configuration, process_args))

    # Находим лучшие параметры
    for result in results:
        param_error, res_x, config, counter, nfev, count = result
        if param_error < best_error:
            best_error = param_error
            best_params = config

    results.sort(key=lambda x: (x[0], int(x[3])))
    five_percent = int(len(results) * 0.05)
    best_results = results[:five_percent]

    # ИЗМЕНЕНО: Используем имя функции для формирования имени файла
    filename = f"{func_name}_5D5000results.txt"
    save_results_to_txt(best_params, best_results, filename)
    return best_params, results


class Model_for_search_optimized:
    def __init__(self, x, func, params, step, min_point, rasp, coeff, stable_iterations, delt):
        self.__x = numpy.copy(x)
        self.func = func
        self.__params = params
        self.step = step
        self.iter = 0
        self.raspred = rasp
        self.stable_iterations = stable_iterations
        self.coeff = coeff
        self.curr_dim = self.__x.shape[0]
        self.counter = 0
        self.delt = delt
        self.min_point_c = min_point

        # Предварительные вычисления
        self.calc_func_in_x = None
        self._x_hash = None

    def calc_and_save_func(self):
        """Векторизованное вычисление функции"""
        if self.calc_func_in_x is None:
            # Векторизованный вызов для всех точек
            self.calc_func_in_x = numpy.array([self.func(self.__params, xi)
                                               for xi in self.__x])

    def vector_residual_batch(self, params, indices=None):
        """Пакетное вычисление невязок"""
        if indices is None:
            indices = slice(None)

        x_batch = self.__x[indices]
        func_batch = self.calc_func_in_x[indices]

        # Векторизованный расчет
        new_res = numpy.array([self.func(params, xi) for xi in x_batch])
        residuals = (new_res - func_batch)**2

        self.counter += len(residuals)
        return residuals

    def total_residual_optimized(self, params):
        """Оптимизированная целевая функция"""
        self.iter += 1

        # Пакетное вычисление всех невязок
        errors = self.vector_residual_batch(params)
        total_error = numpy.sum(errors[errors != float('inf')])

        if self.delt and (self.iter > self.stable_iterations and
                          len(self.__x) > self.min_point_c and
                          self.iter % self.step != 0):
            self.del_points_optimized(total_error, errors)

        return total_error / self.curr_dim

    def del_points_optimized(self, total_error, errors):
        """Оптимизированное удаление точек"""
        if len(errors) == 0 or total_error == 0:
            return

        # Векторизованное вычисление вкладов
        contributions = numpy.abs(errors) / total_error
        contributions = numpy.nan_to_num(contributions, nan=0.0)

        # ПРЕОБРАЗУЕМ К 1D МАССИВУ И ИЗВЛЕКАЕМ ЧИСЛО!
        contributions = contributions.flatten()  # Гарантируем 1D массив

        eps_threshold = numpy.mean(contributions) * self.coeff
        min_contribution_idx = numpy.argmin(contributions)

        # Проверяем, что индекс в пределах массива
        if min_contribution_idx >= len(self.__x):
            return

        # ТЕПЕРЬ ЭТО ТОЧНО БУДЕТ ЧИСЛО!
        min_contribution_value = contributions[min_contribution_idx]

        if min_contribution_value >= eps_threshold:
            return

        # Проверка распределения для кандидата на удаление
        if self.check_rasp_fast(min_contribution_idx):
            self.curr_dim -= 1
            self.__x = numpy.delete(self.__x, min_contribution_idx, axis=0)
            self.calc_func_in_x = numpy.delete(
                self.calc_func_in_x, min_contribution_idx)

    def check_rasp_fast(self, idx):
        """Быстрая проверка распределения с кэшированием"""
        copy_current_x = numpy.delete(self.__x, idx, axis=0).flatten()

        # Кэширование на основе хэша данных
        data_hash = hashlib.md5(copy_current_x.tobytes()).hexdigest()
        cache_key = f"{data_hash}_{self.raspred}"

        if not hasattr(self, '_ks_cache'):
            self._ks_cache = {}

        if cache_key in self._ks_cache:
            return self._ks_cache[cache_key]

        # Быстрая проверка для равномерного распределения
        if self.raspred == 'uniform':
            a, b = numpy.min(copy_current_x), numpy.max(copy_current_x)
            stat, p_value = kstest(
                copy_current_x, 'uniform', args=(a, b - a))
        else:
            stat, p_value = kstest(copy_current_x, self.raspred)

        result = p_value > 0.05
        self._ks_cache[cache_key] = result
        return result

    def get_x(self):
        return self.__x


if __name__ == '__main__':
    # ИЗМЕНЕНО: Загружаем один раз точки для всех функций
    try:
        x = numpy.load('array5d5000_uniform.npy')
        print(f"Загружены существующие точки: {x.shape}")
    except FileNotFoundError:
        # Если файла нет, генерируем новые точки
        print("Генерация новых точек...")
        x = numpy.random.uniform(low=-5.0, high=5.0, size=(5000, 5))
        numpy.save('array5d5000_uniform.npy', x)
        print(f"Сгенерированы и сохранены точки: {x.shape}")

    # ИЗМЕНЕНО: Цикл по всем функциям с их параметрами
    for func_name, config in FUNCTIONS_CONFIG.items():
        print(f"\n{'='*60}")
        print(f"Обработка функции: {func_name}")
        print(f"Параметры: {config['params']}")
        print(f"Начальное предположение: {config['initial_guess']}")
        print('='*60)

        func = config['func']
        params = config['params']
        initial_guess = config['initial_guess']

        # Первый прогон без удаления точек
        problem = Model_for_search_optimized(
            x=x,
            params=params,
            coeff=0.3,
            step=40,
            min_point=30,
            func=func,
            delt=0,
            rasp=distributions["Равномерное"],
            stable_iterations=100
        )

        problem.calc_and_save_func()
        res = basinhopping(problem.total_residual_optimized,
                           initial_guess, niter=10, seed=0)

        print("Параметры без удаления:")
        print(res.x)
        xdel = problem.get_x()
        print("Количество вычислений функции в точке:")
        print(problem.counter)
        print("Количество точек:")
        print(len(xdel))
        print("Количество итераций:")
        print(res.nit)
        print("Количество вызова total_residual:")
        print(res.nfev)

        # Запуск подбора гиперпараметров
        best_params, all_results = hyperparameter_tuning(
            x,
            res.x,
            func,
            func_name,  # Передаем имя функции
            distributions["Равномерное"],
            res.nfev
        )

        print(
            f"Результаты для {func_name} сохранены в файл: {func_name}_5D5000results.txt")

    print("\n" + "="*60)
    print("Обработка всех функций завершена!")
    print("="*60)
