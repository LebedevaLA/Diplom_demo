import numpy
from numpy import array
from scipy.optimize import basinhopping
from sobol import Sobol
from Reverse_problem import Reverse_problem
import test_functions
import graphics

def search_extra_params(x, params, func):
    step_eps_count= {}
    step_eps_otcl = {}
    for step in range(1,30):
        eps = 0.01
        while eps <= 0.11:
            problem = Reverse_problem(x, params, eps, step, 10000, func, 0)
            problem.calc_and_save_func()
            initial_guess = [0.9, 0.5, 4]
            if problem.total_counter <= problem.need_calc:
                res = basinhopping(problem.total_residual, initial_guess,niter=10)
                step_eps_count[(step,eps)] =  problem.counter
                for i in range (problem.copy_x.shape[0]):
                    if (step, eps) not in step_eps_otcl:
                        step_eps_otcl[(step,eps)] = 0
                    step_eps_otcl[(step,eps)] +=abs((problem.Stab_Tanga(params, problem.copy_x[i]) - problem.Stab_Tanga(res.x, problem.copy_x[i]))/(problem.max_func - problem.min_func))*100
                step_eps_otcl[(step,eps)] /=problem.copy_x.shape[0]
                eps+=0.01
            else:
                break
    ans = input("Постороить сетку зависимоси количества итераций от шага и эпселен? (y/n)")
    if (ans == 'y' or ans =='Y'):
        graphics.Grathics_from_dict(step_eps_count)
    ans = input("Постороить сетку зависимоси ошибки от шага и эпселен? (y/n)")
    if (ans == 'y' or ans =='Y'):
       graphics.Grathics_from_dict(step_eps_otcl)