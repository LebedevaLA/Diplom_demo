
import numpy
from numpy import array
from scipy.optimize import basinhopping
from sobol import Sobol
from Reverse_problem import Reverse_problem
import test_functions
import graphics

def create_grid(): #не помню что это
    size_by_dim = [40, 40]
    dim_values = [numpy.linspace(-5, 5, size_by_dim[dim]) for dim in range(2)]
    meshed_values = numpy.meshgrid(*dim_values)
    meshed_values = [v.ravel() for v in meshed_values]
    x = numpy.stack(meshed_values).T
    return x


arr = Sobol(2,100,5,-5)
x = array(arr) 
numpy.savetxt('array.txt', x, fmt='%.7f')
res = 0
params = [1.2, 1.5, 2]
problem_no_del = Reverse_problem(x = x, params = params, eps = 0.07, step = 27, need_calc = 10000, func = test_functions.Stab_Tanga, delt = 0)
problem_no_del.calc_and_save_func()
arr = problem_no_del.get_func_in_x()

print("Максимум и Минимум функции")
print(problem_no_del.max_func)
print(problem_no_del.min_func)
initial_guess = [0.9, 0.5, 4]
while problem_no_del.total_counter <= problem_no_del.need_calc:
    res = basinhopping(problem_no_del.total_residual, initial_guess,niter=10)
print("Результат")
print(res.x)
best_param= problem_no_del.get_best_param()
graphics.Save_Graphic( "Best_params_without_del", best_param)

problem_del = Reverse_problem(x = x, params = params, eps = 0.07, step = 27, need_calc = 10000, func = test_functions.Stab_Tanga, delt = 1)
problem_del.calc_and_save_func()
initial_guess = [0.9, 0.5, 4]
while problem_del.total_counter <= problem_del.need_calc:
    res = basinhopping(problem_del.total_residual, initial_guess,niter=10)
print("Результат")
print(res.x)
best_param1= problem_del.get_best_param()
graphics.Save_Graphic("Best_params_with_del",best_param1)
graphics.Get_two_Graf_from_file("Best_params_without_del","Best_params_with_del","c удалением","без удаления","ошибка","итерация")
