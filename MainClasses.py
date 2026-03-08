import json
from tensorflow import keras
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import warnings
import pickle
import os
import seaborn as sns
from scipy.stats import norm

class Unimodal:
    def __init__(self, function_type=None):
        self.types = ['quadratic', 'absolute', 'gaussian']
        if function_type is None:
            self.func_type = np.random.choice(self.types)
        else:
            self.func_type = function_type

        # Порядок параметров для каждого типа
        if self.func_type == 'quadratic':
            self.param_names = ['a', 'b', 'c']
        elif self.func_type == 'absolute':
            self.param_names = ['a', 'b', 'c']
        elif self.func_type == 'gaussian':
            self.param_names = ['a', 'mu', 'sigma', 'c']

        self.true_params_dict = self._generate_random_params()
        self.true_params = [self.true_params_dict[name] for name in self.param_names]  # список

    def _generate_random_params(self):
        params = {}
        if self.func_type == 'quadratic':
            params['a'] = np.random.uniform(0.1, 10.0) * np.random.choice([-1, 1])
            params['b'] = np.random.uniform(-10.0, 10.0)
            params['c'] = np.random.uniform(-10.0, 10.0)
        elif self.func_type == 'absolute':
            params['a'] = np.random.uniform(0.1, 10.0) * np.random.choice([-1, 1])
            params['b'] = np.random.uniform(-10.0, 10.0)
            params['c'] = np.random.uniform(-10.0, 10.0)
        elif self.func_type == 'gaussian':
            params['a'] = np.random.uniform(0.1, 10.0) * np.random.choice([-1, 1])
            params['mu'] = np.random.uniform(-10.0, 10.0)
            params['sigma'] = np.random.uniform(0.5, 5.0)
            params['c'] = np.random.uniform(-10.0, 10.0)
        return params

    def evaluate(self, params_list, x):
        """params_list: список значений в порядке self.param_names"""
        x = np.asarray(x).flatten()
        if self.func_type == 'quadratic':
            a, b, c = params_list
            return a * (x - b)**2 + c
        elif self.func_type == 'absolute':
            a, b, c = params_list
            return a * np.abs(x - b) + c
        elif self.func_type == 'gaussian':
            a, mu, sigma, c = params_list
            return -a * np.exp(-(x - mu)**2 / (2 * sigma**2)) + c

    def __call__(self, x):
        # для обратной совместимости, используем истинные параметры
        return self.evaluate(self.true_params, x)

    def get_true_params(self):
        return self.true_params.copy()
    
class Periodic:
    def __init__(self, func_type=None):
        self.types = ['sin', 'cos', 'sin_abs', 'sin_squared', 'sin_cos']
        if func_type is None:
            self.func_type = np.random.choice(self.types)
        else:
            self.func_type = func_type

        if self.func_type in ['sin', 'cos', 'sin_abs', 'sin_squared']:
            self.param_names = ['amp', 'freq', 'phase', 'shift']
        elif self.func_type == 'sin_cos':
            self.param_names = ['amp_sin', 'amp_cos', 'freq', 'shift']

        self.true_params_dict = self._generate_random_params()
        self.true_params = [self.true_params_dict[name] for name in self.param_names]

    def _generate_random_params(self):
        params = {}
        if self.func_type in ['sin', 'cos', 'sin_abs', 'sin_squared']:
            params['amp'] = np.random.uniform(0.5, 5.0)
            params['freq'] = np.random.uniform(0.5, 3.0)
            params['phase'] = np.random.uniform(0, 2*np.pi)
            params['shift'] = np.random.uniform(-3.0, 3.0)
        elif self.func_type == 'sin_cos':
            params['amp_sin'] = np.random.uniform(0.5, 3.0)
            params['amp_cos'] = np.random.uniform(0.5, 3.0)
            params['freq'] = np.random.uniform(0.5, 2.0)
            params['shift'] = np.random.uniform(-3.0, 3.0)
        return params

    def evaluate(self, params_list, x):
        x = np.asarray(x).flatten()
        if self.func_type == 'sin':
            amp, freq, phase, shift = params_list
            return amp * np.sin(freq * x + phase) + shift
        elif self.func_type == 'cos':
            amp, freq, phase, shift = params_list
            return amp * np.cos(freq * x + phase) + shift
        elif self.func_type == 'sin_abs':
            amp, freq, phase, shift = params_list
            return amp * np.abs(np.sin(freq * x + phase)) + shift
        elif self.func_type == 'sin_squared':
            amp, freq, phase, shift = params_list
            return amp * (np.sin(freq * x + phase))**2 + shift
        elif self.func_type == 'sin_cos':
            amp_sin, amp_cos, freq, shift = params_list
            return amp_sin * np.sin(freq * x) + amp_cos * np.cos(freq * x) + shift

    def __call__(self, x):
        return self.evaluate(self.true_params, x)

    def get_true_params(self):
        return self.true_params.copy()
    

class Piecewise:
    def __init__(self, func_type=None):
        self.types = [
            'linear_sin', 'linear_cos', 'quadratic_linear',
            'nonlinear_linear_nonlinear', 'linear_nonlinear_linear'
        ]
        if func_type is None:
            self.func_type = np.random.choice(self.types)
        else:
            self.func_type = func_type

        self.params_dict = self._generate_random_params()  # словарь со всеми параметрами
        self.param_names = list(self.params_dict.keys())
        self.true_params = [self.params_dict[name] for name in self.param_names]

        # Устанавливаем точки разрыва
        if self.func_type in ['linear_sin', 'linear_cos', 'quadratic_linear']:
            self.break_point = np.random.uniform(-3, 3)
        elif self.func_type in ['nonlinear_linear_nonlinear', 'linear_nonlinear_linear']:
            b1 = np.random.uniform(-5, 0)
            b2 = np.random.uniform(0, 5)
            self.break1 = b1
            self.break2 = b2

    def _generate_random_params(self):
        params = {}
        if self.func_type == 'linear_sin':
            params['a_left'] = np.random.uniform(0.2, 2.0)
            params['b_left'] = np.random.uniform(-2, 2)
            params['amp_right'] = np.random.uniform(0.5, 3.0)
            params['freq_right'] = np.random.uniform(0.5, 2.0)
            params['phase_right'] = np.random.uniform(0, 2*np.pi)
            params['shift_right'] = np.random.uniform(-2, 2)
        elif self.func_type == 'linear_cos':
            params['a_left'] = np.random.uniform(0.2, 2.0)
            params['b_left'] = np.random.uniform(-2, 2)
            params['amp_right'] = np.random.uniform(0.5, 3.0)
            params['freq_right'] = np.random.uniform(0.5, 2.0)
            params['phase_right'] = np.random.uniform(0, 2*np.pi)
            params['shift_right'] = np.random.uniform(-2, 2)
        elif self.func_type == 'quadratic_linear':
            params['a_left'] = np.random.uniform(0.2, 2.0)
            params['b_left'] = np.random.uniform(-2, 2)
            params['c_left'] = np.random.uniform(-2, 2)
            params['a_right'] = np.random.uniform(0.2, 2.0)
            params['b_right'] = np.random.uniform(-2, 2)
        elif self.func_type == 'nonlinear_linear_nonlinear':
            left_type = np.random.choice(['quadratic', 'sin', 'cos'])
            if left_type == 'quadratic':
                params['left_a'] = np.random.uniform(0.2, 2.0)
                params['left_b'] = np.random.uniform(-2, 2)
                params['left_c'] = np.random.uniform(-2, 2)
                params['left_type'] = 'quadratic'
            elif left_type == 'sin':
                params['left_amp'] = np.random.uniform(0.5, 3.0)
                params['left_freq'] = np.random.uniform(0.5, 2.0)
                params['left_phase'] = np.random.uniform(0, 2*np.pi)
                params['left_shift'] = np.random.uniform(-2, 2)
                params['left_type'] = 'sin'
            elif left_type == 'cos':
                params['left_amp'] = np.random.uniform(0.5, 3.0)
                params['left_freq'] = np.random.uniform(0.5, 2.0)
                params['left_phase'] = np.random.uniform(0, 2*np.pi)
                params['left_shift'] = np.random.uniform(-2, 2)
                params['left_type'] = 'cos'
            params['mid_a'] = np.random.uniform(0.2, 2.0)
            params['mid_b'] = np.random.uniform(-2, 2)
            right_type = np.random.choice(['quadratic', 'sin', 'cos'])
            if right_type == 'quadratic':
                params['right_a'] = np.random.uniform(0.2, 2.0)
                params['right_b'] = np.random.uniform(-2, 2)
                params['right_c'] = np.random.uniform(-2, 2)
                params['right_type'] = 'quadratic'
            elif right_type == 'sin':
                params['right_amp'] = np.random.uniform(0.5, 3.0)
                params['right_freq'] = np.random.uniform(0.5, 2.0)
                params['right_phase'] = np.random.uniform(0, 2*np.pi)
                params['right_shift'] = np.random.uniform(-2, 2)
                params['right_type'] = 'sin'
            elif right_type == 'cos':
                params['right_amp'] = np.random.uniform(0.5, 3.0)
                params['right_freq'] = np.random.uniform(0.5, 2.0)
                params['right_phase'] = np.random.uniform(0, 2*np.pi)
                params['right_shift'] = np.random.uniform(-2, 2)
                params['right_type'] = 'cos'
        elif self.func_type == 'linear_nonlinear_linear':
            params['left_a'] = np.random.uniform(0.2, 2.0)
            params['left_b'] = np.random.uniform(-2, 2)
            mid_type = np.random.choice(['quadratic', 'sin', 'cos'])
            if mid_type == 'quadratic':
                params['mid_a'] = np.random.uniform(0.2, 2.0)
                params['mid_b'] = np.random.uniform(-2, 2)
                params['mid_c'] = np.random.uniform(-2, 2)
                params['mid_type'] = 'quadratic'
            elif mid_type == 'sin':
                params['mid_amp'] = np.random.uniform(0.5, 3.0)
                params['mid_freq'] = np.random.uniform(0.5, 2.0)
                params['mid_phase'] = np.random.uniform(0, 2*np.pi)
                params['mid_shift'] = np.random.uniform(-2, 2)
                params['mid_type'] = 'sin'
            elif mid_type == 'cos':
                params['mid_amp'] = np.random.uniform(0.5, 3.0)
                params['mid_freq'] = np.random.uniform(0.5, 2.0)
                params['mid_phase'] = np.random.uniform(0, 2*np.pi)
                params['mid_shift'] = np.random.uniform(-2, 2)
                params['mid_type'] = 'cos'
            params['right_a'] = np.random.uniform(0.2, 2.0)
            params['right_b'] = np.random.uniform(-2, 2)
        return params

    def evaluate(self, params_list, x):
        """params_list: список значений в порядке self.param_names"""
        # Преобразуем список в словарь для удобства использования в коде
        p = dict(zip(self.param_names, params_list))
        x = np.asarray(x).flatten()
        y = np.zeros_like(x)

        if self.func_type in ['linear_sin', 'linear_cos', 'quadratic_linear']:
            left_mask = x <= self.break_point
            right_mask = ~left_mask

            if self.func_type == 'linear_sin':
                y[left_mask] = p['a_left'] * x[left_mask] + p['b_left']
                y[right_mask] = (p['amp_right'] * np.sin(p['freq_right'] * x[right_mask] + p['phase_right'])
                                 + p['shift_right'])
            elif self.func_type == 'linear_cos':
                y[left_mask] = p['a_left'] * x[left_mask] + p['b_left']
                y[right_mask] = (p['amp_right'] * np.cos(p['freq_right'] * x[right_mask] + p['phase_right'])
                                 + p['shift_right'])
            elif self.func_type == 'quadratic_linear':
                y[left_mask] = p['a_left'] * (x[left_mask] - p['b_left'])**2 + p['c_left']
                y[right_mask] = p['a_right'] * x[right_mask] + p['b_right']

        elif self.func_type == 'nonlinear_linear_nonlinear':
            left_mask = x <= self.break1
            mid_mask = (x > self.break1) & (x <= self.break2)
            right_mask = x > self.break2

            lt = p['left_type']
            if lt == 'quadratic':
                y[left_mask] = p['left_a'] * (x[left_mask] - p['left_b'])**2 + p['left_c']
            elif lt == 'sin':
                y[left_mask] = p['left_amp'] * np.sin(p['left_freq'] * x[left_mask] + p['left_phase']) + p['left_shift']
            elif lt == 'cos':
                y[left_mask] = p['left_amp'] * np.cos(p['left_freq'] * x[left_mask] + p['left_phase']) + p['left_shift']

            y[mid_mask] = p['mid_a'] * x[mid_mask] + p['mid_b']

            rt = p['right_type']
            if rt == 'quadratic':
                y[right_mask] = p['right_a'] * (x[right_mask] - p['right_b'])**2 + p['right_c']
            elif rt == 'sin':
                y[right_mask] = p['right_amp'] * np.sin(p['right_freq'] * x[right_mask] + p['right_phase']) + p['right_shift']
            elif rt == 'cos':
                y[right_mask] = p['right_amp'] * np.cos(p['right_freq'] * x[right_mask] + p['right_phase']) + p['right_shift']

        elif self.func_type == 'linear_nonlinear_linear':
            left_mask = x <= self.break1
            mid_mask = (x > self.break1) & (x <= self.break2)
            right_mask = x > self.break2

            y[left_mask] = p['left_a'] * x[left_mask] + p['left_b']

            mt = p['mid_type']
            if mt == 'quadratic':
                y[mid_mask] = p['mid_a'] * (x[mid_mask] - p['mid_b'])**2 + p['mid_c']
            elif mt == 'sin':
                y[mid_mask] = p['mid_amp'] * np.sin(p['mid_freq'] * x[mid_mask] + p['mid_phase']) + p['mid_shift']
            elif mt == 'cos':
                y[mid_mask] = p['mid_amp'] * np.cos(p['mid_freq'] * x[mid_mask] + p['mid_phase']) + p['mid_shift']

            y[right_mask] = p['right_a'] * x[right_mask] + p['right_b']

        return y

    def __call__(self, x):
        return self.evaluate(self.true_params, x)

    def get_true_params(self):
        return self.true_params.copy()


class UnimodalGenerator:
    def __init__(self, x_vals):
        self.x_vals = x_vals

    def generate(self, n_functions=15):
        functions = []
        for _ in range(n_functions):
            func = Unimodal()
            y = func(self.x_vals)  # использует истинные параметры
            functions.append({
                'class': 'unimodal',
                'type': func.func_type,
                'params': func.get_true_params(),  # список
                'true_params_dict': func.true_params_dict,  # словарь (опционально)
                'func_obj': func,
                'x': self.x_vals.copy(),
                'y': y
            })
        return functions
  
class PeriodicGenerator:
    def __init__(self, x_vals):
        self.x_vals = x_vals

    def generate(self, n_functions=15):
        functions = []
        for _ in range(n_functions):
            func = Periodic()
            y = func(self.x_vals)
            functions.append({
                'class': 'periodic',
                'type': func.func_type,
                'params': func.get_true_params(),
                'true_params_dict': func.true_params_dict,
                'func_obj': func,
                'x': self.x_vals.copy(),
                'y': y
            })
        return functions


class PiecewiseGenerator:
    def __init__(self, x_vals):
        self.x_vals = x_vals

    def generate(self, n_functions=15):
        functions = []
        for _ in range(n_functions):
            func = Piecewise()
            y = func(self.x_vals)
            data = {
                'class': 'piecewise',
                'type': func.func_type,
                'params': func.get_true_params(),  # список
                'true_params_dict': func.params_dict,  # словарь
                'func_obj': func,
                'x': self.x_vals.copy(),
                'y': y
            }
            if hasattr(func, 'break_point'):
                data['break_point'] = func.break_point
            if hasattr(func, 'break1') and hasattr(func, 'break2'):
                data['break1'] = func.break1
                data['break2'] = func.break2
            functions.append(data)
        return functions

def plot_class_functions(data, class_name, n_cols=5):
    n_funcs = len(data)
    n_rows = (n_funcs + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    axes = axes.flatten()
    for i, item in enumerate(data):
        axes[i].plot(item['x'], item['y'])
        axes[i].set_title(f"{item['type']}")
        axes[i].grid(True)
        # Добавляем небольшой отступ по Y для лучшей видимости
        y_min, y_max = min(item['y']), max(item['y'])
        y_range = y_max - y_min
        axes[i].set_ylim(y_min - 0.1*y_range, y_max + 0.1*y_range)
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle(f"Класс: {class_name}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    x_vals = np.linspace(-16, 16, 100)
    np.save('x_vals.npy', x_vals)

    unimodal_gen = UnimodalGenerator(x_vals)
    periodic_gen = PeriodicGenerator(x_vals)
    piecewise_gen = PiecewiseGenerator(x_vals)

    unimodal_data = unimodal_gen.generate(15)
    periodic_data = periodic_gen.generate(15)
    piecewise_data = piecewise_gen.generate(15)

    all_train_data = {
        'unimodal': unimodal_data,
        'periodic': periodic_data,
        'piecewise': piecewise_data
    }
    with open('train_functions.pkl', 'wb') as f:
        pickle.dump(all_train_data, f)

    print("Данные сохранены")
    # Визуализация 
    plot_class_functions(unimodal_data, 'Unimodal')
    plot_class_functions(periodic_data, 'Periodic')
    plot_class_functions(piecewise_data, 'Piecewise')